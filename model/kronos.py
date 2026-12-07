import numpy as np
import pandas as pd
import torch
from huggingface_hub import PyTorchModelHubMixin
import hashlib
import inspect
import json
import secrets
from pathlib import Path

from kronos_ops.checkpoint_pairing import require_pair, bind_local_checkpoint_pairing

from model.forecast import ForecastResult, COLUMNS

from tqdm import trange

from model.module import *
from model.timeframes import TIMEFRAME_NAMES, TIMEFRAME_IDS, validate_timeframes, timeframe_id


class _CheckpointConfigRequired:
    """Refuse to build a model when the checkpoint's config.json was not found or belongs to another class.

    Without this the hub mixin calls the class with no settings, and a missing or wrong path ends in
    "__init__() missing 16 required positional arguments".
    """

    @classmethod
    def _from_pretrained(cls, *, model_id, **kwargs):
        missing = [name for name, parameter in inspect.signature(cls.__init__).parameters.items()
                   if name != "self" and parameter.default is parameter.empty
                   and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
                   and name not in kwargs]
        if missing:
            raise FileNotFoundError(
                f"{cls.__name__}: no usable config.json for {model_id!r} (settings not found: {', '.join(missing)}). "
                "The checkpoint was not downloaded, the path is wrong, or it belongs to another class; "
                "pass a directory that holds config.json and model.safetensors of this class.")
        module = super()._from_pretrained(model_id=model_id, **kwargs)
        if Path(model_id).is_dir():
            bind_local_checkpoint_pairing(module, model_id,
                                          kind="tokenizer" if cls.__name__ == "KronosTokenizer" else "model")
        return module

    def checkpoint_config(self):
        """Return the settings used to construct this native checkpoint."""
        return json.loads(json.dumps(self._checkpoint_config))


class KronosTokenizer(_CheckpointConfigRequired, nn.Module, PyTorchModelHubMixin):
    """
    KronosTokenizer module for tokenizing input data using a hybrid quantization approach.

    This tokenizer utilizes a combination of encoder and decoder Transformer blocks
    along with the Binary Spherical Quantization (BSQuantizer) to compress and decompress input data.

    Args:
           d_in (int): Input dimension.
           d_model (int): Model dimension.
           n_heads (int): Number of attention heads.
           ff_dim (int): Feed-forward dimension.
           n_enc_layers (int): Number of encoder layers.
           n_dec_layers (int): Number of decoder layers.
           ffn_dropout_p (float): Dropout probability for feed-forward networks.
           attn_dropout_p (float): Dropout probability for attention mechanisms.
           resid_dropout_p (float): Dropout probability for residual connections.
           s1_bits (int): Number of bits for the pre token in BSQuantizer.
           s2_bits (int): Number of bits for the post token in BSQuantizer.
           beta (float): Beta parameter for BSQuantizer.
           gamma0 (float): Gamma0 parameter for BSQuantizer.
           gamma (float): Gamma parameter for BSQuantizer.
           zeta (float): Zeta parameter for BSQuantizer.
           group_size (int): Group size parameter for BSQuantizer.

    """

    def __init__(self, d_in, d_model, n_heads, ff_dim, n_enc_layers, n_dec_layers, ffn_dropout_p, attn_dropout_p, resid_dropout_p, s1_bits, s2_bits, beta, gamma0, gamma, zeta, group_size):

        super().__init__()
        self._checkpoint_config = {
            "d_in": d_in,
            "d_model": d_model,
            "n_heads": n_heads,
            "ff_dim": ff_dim,
            "n_enc_layers": n_enc_layers,
            "n_dec_layers": n_dec_layers,
            "ffn_dropout_p": ffn_dropout_p,
            "attn_dropout_p": attn_dropout_p,
            "resid_dropout_p": resid_dropout_p,
            "s1_bits": s1_bits,
            "s2_bits": s2_bits,
            "beta": beta,
            "gamma0": gamma0,
            "gamma": gamma,
            "zeta": zeta,
            "group_size": group_size,
        }
        self.d_in = d_in
        self.d_model = d_model
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.enc_layers = n_enc_layers
        self.dec_layers = n_dec_layers
        self.ffn_dropout_p = ffn_dropout_p
        self.attn_dropout_p = attn_dropout_p
        self.resid_dropout_p = resid_dropout_p

        self.s1_bits = s1_bits
        self.s2_bits = s2_bits
        self.codebook_dim = s1_bits + s2_bits # Total dimension of the codebook after quantization
        self.embed = nn.Linear(self.d_in, self.d_model)
        self.head = nn.Linear(self.d_model, self.d_in)

        # Encoder Transformer Blocks
        self.encoder = nn.ModuleList([
            TransformerBlock(self.d_model, self.n_heads, self.ff_dim, self.ffn_dropout_p, self.attn_dropout_p, self.resid_dropout_p)
            for _ in range(self.enc_layers - 1)
        ])
        # Decoder Transformer Blocks
        self.decoder = nn.ModuleList([
            TransformerBlock(self.d_model, self.n_heads, self.ff_dim, self.ffn_dropout_p, self.attn_dropout_p, self.resid_dropout_p)
            for _ in range(self.dec_layers - 1)
        ])
        self.quant_embed = nn.Linear(in_features=self.d_model, out_features=self.codebook_dim) # Linear layer before quantization
        self.post_quant_embed_pre = nn.Linear(in_features=self.s1_bits, out_features=self.d_model) # Linear layer after quantization (pre part - s1 bits)
        self.post_quant_embed = nn.Linear(in_features=self.codebook_dim, out_features=self.d_model) # Linear layer after quantization (full codebook)
        self.tokenizer = BSQuantizer(self.s1_bits, self.s2_bits, beta, gamma0, gamma, zeta, group_size) # BSQuantizer module

    def forward(self, x):
        """
        Forward pass of the KronosTokenizer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_in).

        Returns:
            tuple: A tuple containing:
                - tuple: (z_pre, z) - Reconstructed outputs from decoder with s1_bits and full codebook respectively,
                         both of shape (batch_size, seq_len, d_in).
                - torch.Tensor: bsq_loss - Loss from the BSQuantizer.
                - torch.Tensor: quantized - Quantized representation from BSQuantizer.
                - torch.Tensor: z_indices - Indices from the BSQuantizer.
        """
        z = self.embed(x)

        for layer in self.encoder:
            z = layer(z)

        z = self.quant_embed(z) # (B, T, codebook)

        bsq_loss, quantized, z_indices = self.tokenizer(z)

        quantized_pre = quantized[:, :, :self.s1_bits] # Extract the first part of quantized representation (s1_bits)
        z_pre = self.post_quant_embed_pre(quantized_pre)

        z = self.post_quant_embed(quantized)

        # Decoder layers (for pre part - s1 bits)
        for layer in self.decoder:
            z_pre = layer(z_pre)
        z_pre = self.head(z_pre)

        # Decoder layers (for full codebook)
        for layer in self.decoder:
            z = layer(z)
        z = self.head(z)

        return (z_pre, z), bsq_loss, quantized, z_indices

    def indices_to_bits(self, x, half=False):
        """
        Converts indices to bit representations and scales them.

        Args:
            x (torch.Tensor): Indices tensor.
            half (bool, optional): Whether to process only half of the codebook dimension. Defaults to False.

        Returns:
            torch.Tensor: Bit representation tensor.
        """
        if half:
            x1 = x[0] # Assuming x is a tuple of indices if half is True
            x2 = x[1]
            mask1 = 2 ** torch.arange(self.s1_bits, device=x1.device, dtype=torch.long) # Create a mask for s1 bit extraction
            mask2 = 2 ** torch.arange(self.s2_bits, device=x2.device, dtype=torch.long) # Create a mask for s2 bit extraction
            x1 = (x1.unsqueeze(-1) & mask1) != 0 # Extract bits for the first half
            x2 = (x2.unsqueeze(-1) & mask2) != 0 # Extract bits for the second half
            x = torch.cat([x1, x2], dim=-1) # Concatenate the bit representations
        else:
            mask = 2 ** torch.arange(self.codebook_dim, device=x.device, dtype=torch.long) # Create a mask for bit extraction
            x = (x.unsqueeze(-1) & mask) != 0 # Extract bits

        x = x.float() * 2 - 1 # Convert boolean to bipolar (-1, 1)
        q_scale = 1. / (self.codebook_dim ** 0.5) # Scaling factor
        x = x * q_scale
        return x

    def encode(self, x, half=False):
        """
        Encodes the input data into quantized indices.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_in).
            half (bool, optional): Whether to use half quantization in BSQuantizer. Defaults to False.

        Returns:
            torch.Tensor: Quantized indices from BSQuantizer.
        """
        z = self.embed(x)
        for layer in self.encoder:
            z = layer(z)
        z = self.quant_embed(z)

        bsq_loss, quantized, z_indices = self.tokenizer(z, half=half, collect_metrics=False)
        return z_indices

    def decode(self, x, half=False):
        """
        Decodes quantized indices back to the input data space.

        Args:
            x (torch.Tensor): Quantized indices tensor.
            half (bool, optional): Whether the indices were generated with half quantization. Defaults to False.

        Returns:
            torch.Tensor: Reconstructed output tensor of shape (batch_size, seq_len, d_in).
        """
        quantized = self.indices_to_bits(x, half)
        z = self.post_quant_embed(quantized)
        for layer in self.decoder:
            z = layer(z)
        z = self.head(z)
        return z


class Kronos(_CheckpointConfigRequired, nn.Module, PyTorchModelHubMixin):
    """
    Kronos Model.

    Args:
        s1_bits (int): Number of bits for pre tokens.
        s2_bits (int): Number of bits for post tokens.
        n_layers (int): Number of Transformer blocks.
        d_model (int): Dimension of the model's embeddings and hidden states.
        n_heads (int): Number of attention heads in the MultiheadAttention layers.
        ff_dim (int): Dimension of the feedforward network in the Transformer blocks.
        ffn_dropout_p (float): Dropout probability for the feedforward network.
        attn_dropout_p (float): Dropout probability for the attention layers.
        resid_dropout_p (float): Dropout probability for residual connections.
        token_dropout_p (float): Dropout probability for token embeddings.
        learn_te (bool): Whether to use learnable temporal embeddings.
        timeframes (list or tuple): Supported canonical timeframe names. Empty keeps
            the pretrained five-column stamp contract; enabled models require six.
    """

    def __init__(self, s1_bits, s2_bits, n_layers, d_model, n_heads, ff_dim, ffn_dropout_p, attn_dropout_p, resid_dropout_p, token_dropout_p, learn_te, timeframes=()):
        super().__init__()
        self._checkpoint_config = {
            "s1_bits": s1_bits,
            "s2_bits": s2_bits,
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "ff_dim": ff_dim,
            "ffn_dropout_p": ffn_dropout_p,
            "attn_dropout_p": attn_dropout_p,
            "resid_dropout_p": resid_dropout_p,
            "token_dropout_p": token_dropout_p,
            "learn_te": learn_te,
            "timeframes": [],
        }
        self.s1_bits = s1_bits
        self.s2_bits = s2_bits
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.learn_te = learn_te
        self.ff_dim = ff_dim
        self.ffn_dropout_p = ffn_dropout_p
        self.attn_dropout_p = attn_dropout_p
        self.resid_dropout_p = resid_dropout_p
        self.token_dropout_p = token_dropout_p

        self.s1_vocab_size = 2 ** self.s1_bits
        self.token_drop = nn.Dropout(self.token_dropout_p)
        self.embedding = HierarchicalEmbedding(self.s1_bits, self.s2_bits, self.d_model)
        self.time_emb = TemporalEmbedding(self.d_model, self.learn_te)
        self.transformer = nn.ModuleList([
            TransformerBlock(self.d_model, self.n_heads, self.ff_dim, self.ffn_dropout_p, self.attn_dropout_p, self.resid_dropout_p)
            for _ in range(self.n_layers)
        ])
        self.norm = RMSNorm(self.d_model)
        self.dep_layer = DependencyAwareLayer(self.d_model)
        self.head = DualHead(self.s1_bits, self.s2_bits, self.d_model)
        self.apply(self._init_weights)
        self.timeframes = ()
        if timeframes:
            self.configure_timeframes(timeframes)
        else:
            validate_timeframes(timeframes)

    def configure_timeframes(self, names):
        """Enable one shared model with zero-initialized canonical conditioning."""
        names = validate_timeframes(names)
        if not names:
            raise ValueError("configure_timeframes requires at least one timeframe")
        if self.timeframes:
            if names != self.timeframes:
                raise ValueError("Cannot change the configured timeframe selection")
            return self
        if hasattr(self, "_adapter_lineage"):
            raise ValueError("Configure timeframes before injecting adapters")
        reference = self.embedding.emb_s1.weight
        # _weight avoids a random initializer: enabling conditioning preserves RNG
        # state as well as all pretrained weights and initial numerical behavior.
        self.timeframe_embedding = nn.Embedding(
            len(TIMEFRAME_NAMES), self.d_model,
            _weight=reference.new_zeros(len(TIMEFRAME_NAMES), self.d_model))
        self.timeframes = names
        self._checkpoint_config["timeframes"] = list(names)
        self.conditioning_identity = json.dumps(
            {"registry": dict(TIMEFRAME_IDS), "timeframes": list(names)},
            sort_keys=True, separators=(",", ":"))
        self._hub_mixin_config = dict(getattr(self, "_hub_mixin_config", None) or {})
        self._hub_mixin_config["timeframes"] = list(names)
        return self

    def validate_timeframe_stamps(self, stamp):
        """Reject absent, fractional, unsupported or mixed per-series identities."""
        if stamp is None or stamp.ndim != 3 or stamp.shape[-1] != 6 or stamp.shape[1] == 0:
            raise ValueError("Conditioned model requires [B,L,6] stamps with timeframe identity")
        ids = stamp[..., 5]
        if not torch.isfinite(ids).all() or not (ids == ids.round()).all():
            raise ValueError("Timeframe IDs must be finite canonical integers")
        supported = torch.zeros_like(ids, dtype=torch.bool)
        for name in self.timeframes:
            supported |= ids == TIMEFRAME_IDS[name]
        if not supported.all():
            raise ValueError("Timeframe ID is not supported by this conditioned model")
        if not (ids == ids[:, :1]).all():
            raise ValueError("Each series must contain one consistent timeframe identity")
        return ids.long()

    def _add_temporal_embedding(self, x, stamp):
        if self.timeframes:
            ids = self.validate_timeframe_stamps(stamp)
            if stamp.shape[:2] != x.shape[:2]:
                raise ValueError("Temporal stamps must match token batch and sequence")
            return x + self.time_emb(stamp[..., :5]) + self.timeframe_embedding(ids)
        if stamp is not None:
            if stamp.ndim != 3 or stamp.shape[-1] != 5 or stamp.shape[:2] != x.shape[:2]:
                raise ValueError("Legacy model requires [B,L,5] temporal stamps")
            return x + self.time_emb(stamp)
        return x

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=self.embedding.d_model ** -0.5)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, s1_ids, s2_ids, stamp=None, padding_mask=None, use_teacher_forcing=False, s1_targets=None):
        """
        Args:
            s1_ids (torch.Tensor): Input tensor of s1 token IDs. Shape: [batch_size, seq_len]
            s2_ids (torch.Tensor): Input tensor of s2 token IDs. Shape: [batch_size, seq_len]
            stamp (torch.Tensor, optional): [B,L,5] calendar fields, or required [B,L,6]
                with canonical timeframe ID last for a conditioned model.
            padding_mask (torch.Tensor, optional): Mask for padding tokens. Shape: [batch_size, seq_len]. Defaults to None.
            use_teacher_forcing (bool, optional): Whether to use teacher forcing for s1 decoding. Defaults to False.
            s1_targets (torch.Tensor, optional): Target s1 token IDs for teacher forcing. Shape: [batch_size, seq_len]. Defaults to None.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - s1 logits: Logits for s1 token predictions. Shape: [batch_size, seq_len, s1_vocab_size]
                - s2_logits: Logits for s2 token predictions, conditioned on s1. Shape: [batch_size, seq_len, s2_vocab_size]
        """
        x = self.embedding([s1_ids, s2_ids])
        x = self._add_temporal_embedding(x, stamp)
        x = self.token_drop(x)

        for layer in self.transformer:
            x = layer(x, key_padding_mask=padding_mask)

        x = self.norm(x)

        s1_logits = self.head(x)

        if use_teacher_forcing:
            sibling_embed = self.embedding.emb_s1(s1_targets)
        else:
            s1_probs = F.softmax(s1_logits.detach(), dim=-1)
            sample_s1_ids = torch.multinomial(s1_probs.view(-1, self.s1_vocab_size), 1).view(s1_ids.shape)
            sibling_embed = self.embedding.emb_s1(sample_s1_ids)

        x2 = self.dep_layer(x, sibling_embed, key_padding_mask=padding_mask) # Dependency Aware Layer: Condition on s1 embeddings
        s2_logits = self.head.cond_forward(x2)
        return s1_logits, s2_logits

    def decode_s1(self, s1_ids, s2_ids, stamp=None, padding_mask=None, *, output_hidden_states=False):
        """
        Decodes only the s1 tokens.

        This method performs a forward pass to predict only s1 tokens. It returns the s1 logits
        and the context representation from the Transformer, which can be used for subsequent s2 decoding.

        Args:
            s1_ids (torch.Tensor): Input tensor of s1 token IDs. Shape: [batch_size, seq_len]
            s2_ids (torch.Tensor): Input tensor of s2 token IDs. Shape: [batch_size, seq_len]
            stamp (torch.Tensor, optional): [B,L,5] calendar fields, or required [B,L,6]
                with canonical timeframe ID last for a conditioned model.
            padding_mask (torch.Tensor, optional): Mask for padding tokens. Shape: [batch_size, seq_len]. Defaults to None.

            output_hidden_states (bool): Return each transformer block output before the final
                RMSNorm as a third tuple element. Off by default.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - s1 logits: Logits for s1 token predictions. Shape: [batch_size, seq_len, s1_vocab_size]
                - context: Context representation from the Transformer. Shape: [batch_size, seq_len, d_model]
        """
        if not isinstance(output_hidden_states, bool):
            raise ValueError("output_hidden_states must be boolean")
        hidden_states = [] if output_hidden_states else None
        x = self.embedding([s1_ids, s2_ids])
        x = self._add_temporal_embedding(x, stamp)
        x = self.token_drop(x)

        for layer in self.transformer:
            x = layer(x, key_padding_mask=padding_mask)
            if output_hidden_states:
                hidden_states.append(x)

        x = self.norm(x)

        s1_logits = self.head(x)
        if output_hidden_states:
            return s1_logits, x, tuple(hidden_states)
        return s1_logits, x

    def decode_s2(self, context, s1_ids, padding_mask=None):
        """
        Decodes the s2 tokens, conditioned on the context and s1 tokens.

        This method decodes s2 tokens based on a pre-computed context representation (typically from `decode_s1`)
        and the s1 token IDs. It uses the dependency-aware layer and the conditional s2 head to predict s2 tokens.

        Args:
            context (torch.Tensor): Context representation from the transformer (output of decode_s1).
                                     Shape: [batch_size, seq_len, d_model]
            s1_ids (torch.Tensor): Tokens for the context suffix. Shape: [batch_size, query_len], query_len <= seq_len.
            padding_mask (torch.Tensor, optional): Mask for padding tokens. Shape: [batch_size, seq_len]. Defaults to None.

        Returns:
            torch.Tensor: s2 logits. Shape: [batch_size, query_len, s2_vocab_size]
        """
        sibling_embed = self.embedding.emb_s1(s1_ids)
        x2 = self.dep_layer(context, sibling_embed, key_padding_mask=padding_mask)
        return self.head.cond_forward(x2)

    supports_kv_cache = True
    supports_s2_cache = True
    backend = "torch"

    def prepare_s2_cache(self, context, cache, capacity):
        return self.dep_layer.cross_attn.cache_context(context, cache, capacity)

    def decode_s2_cached(self, context, s1_ids, cache, capacity):
        sibling_embed = self.embedding.emb_s1(s1_ids)
        x2, cache = self.dep_layer.forward_cached(context, sibling_embed, cache, capacity)
        return self.head.cond_forward(x2), cache

    def decode_s1_last(self, s1_ids, s2_ids, stamp=None):
        """Project only the final row while preserving the full s2 context."""
        x = self.embedding([s1_ids, s2_ids])
        x = self._add_temporal_embedding(x, stamp)
        x = self.token_drop(x)
        for layer in self.transformer:
            x = layer(x)
        x = self.norm(x)
        return self.head(x[:, -1:]), x

    def decode_s1_cached(self, s1_ids, s2_ids, stamp, cache, capacity):
        """Prefill or append; cache belongs exclusively to the current request."""
        if self.training:
            raise ValueError("KV caching requires eval mode.")
        x = self.embedding([s1_ids, s2_ids])
        x = self._add_temporal_embedding(x, stamp)
        if cache is None:
            cache = {"layers": [None] * len(self.transformer), "length": 0}
            if self.timeframes:
                cache["timeframe_ids"] = stamp[:, 0, 5].clone()
        elif self.timeframes:
            identities = cache.get("timeframe_ids")
            if identities is None or identities.shape != stamp[:, 0, 5].shape or not torch.equal(identities, stamp[:, 0, 5]):
                raise ValueError("KV cache timeframe identity mismatch")
        start = cache["length"]
        end = start + x.shape[1]
        if end > capacity:
            raise ValueError("KV cache cannot slide.")
        for i, layer in enumerate(self.transformer):
            x, cache["layers"][i] = layer.forward_cached(x, cache["layers"][i], capacity)
        x = self.norm(x)
        if "context" not in cache:
            cache["context"] = x.new_empty(x.shape[0], capacity, x.shape[-1])
        cache["context"][:, start:end] = x
        cache["length"] = end
        return self.head(x[:, -1:]), cache["context"][:, :end], cache


def top_k_top_p_filtering(
        logits,
        top_k: int | None = 0,
        top_p: float | None = 1.0,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
):
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    Args:
        logits: logits distribution shape (batch size, vocabulary size)
        if top_k > 0: keep only top k tokens with highest probability (top-k filtering).
        if top_p < 1.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
            Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
        Make sure we keep at least min_tokens_to_keep per batch example in the output
    From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
    """
    top_k = 0 if top_k is None else top_k
    top_p = 1.0 if top_p is None else top_p
    filtered_logits = logits.clone()

    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), filtered_logits.size(-1))  # Safety check
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = filtered_logits < torch.topk(filtered_logits, top_k)[0][..., -1, None]
        filtered_logits.masked_fill_(indices_to_remove, filter_value)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            # Keep at least min_tokens_to_keep (set to min_tokens_to_keep-1 because we add the first one below)
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        filtered_logits.masked_fill_(indices_to_remove, filter_value)

    return filtered_logits


def sample_from_logits(logits, temperature=1.0, top_k=None, top_p=None, sample_logits=True, generator=None):
    top_k = 0 if top_k is None else top_k
    top_p = 1.0 if top_p is None else top_p
    if temperature != 1.0:  # dividing by one is exact, so it is skipped
        logits = logits / temperature
    if top_k > 0 or top_p < 1.0:
        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

    probs = F.softmax(logits, dim=-1)

    if not sample_logits:
        _, x = torch.topk(probs, k=1, dim=-1)
    else:
        # MPS has no device-local Generator; keep its sampling stream on CPU.
        sample_probs = probs if generator is None or generator.device.type == probs.device.type else probs.cpu()
        x = torch.multinomial(sample_probs, num_samples=1, generator=generator).to(probs.device)

    return x


def enforce_ohlc_invariants(preds, open_idx=0, high_idx=1, low_idx=2, close_idx=3, volume_idx=4, amount_idx=5):
    """Project decoded predictions onto basic OHLCV validity constraints."""
    preds = np.array(preds, copy=True)
    open_values = preds[..., open_idx]
    high_values = preds[..., high_idx]
    low_values = preds[..., low_idx]
    close_values = preds[..., close_idx]

    preds[..., high_idx] = np.maximum.reduce([high_values, open_values, close_values])
    preds[..., low_idx] = np.minimum.reduce([low_values, open_values, close_values])

    if volume_idx is not None and preds.shape[-1] > volume_idx:
        preds[..., volume_idx] = np.maximum(preds[..., volume_idx], 0.0)
    if amount_idx is not None and preds.shape[-1] > amount_idx:
        preds[..., amount_idx] = np.maximum(preds[..., amount_idx], 0.0)
    return preds


def _validate_request(batch, history, horizon, samples, context, T, top_k, top_p):
    for name, value in (("batch", batch), ("history", history), ("pred_len", horizon),
                        ("sample_count", samples), ("max_context", context)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive.")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer.")
    if not np.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1].")
    batch, history, horizon, samples, context = map(int, (batch, history, horizon, samples, context))
    # Explicit request bound, independent of available RAM/device memory.
    if batch * samples * (history + horizon + context) > 2_000_000:
        raise ValueError("Forecast request exceeds the 2,000,000 token-slot allocation bound.")
    return batch, history, horizon, samples, context


def _request_seed(seed):
    if seed is None:
        return secrets.randbits(63)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63).")
    return int(seed)


FORECAST_WORKSPACE_BOUND = 2**30


def forecast_workspace_bytes(model, tokenizer, *, batch, sample_count, max_context, history):
    """Estimated explicit KV/context/workspace bytes before encoding and sample expansion.

    Vendor attention kernels may still require additional temporary workspace.
    """
    width = int(getattr(model, "d_model", 1024))
    layers = int(getattr(model, "n_layers", 12))
    estimate = batch * sample_count * max_context * width * (2 * layers + 8) * 4
    return estimate + batch * history * int(getattr(tokenizer, "d_model", 1024)) * 32


def max_forecast_batch(model, tokenizer, *, sample_count, max_context, history, limit=64):
    """Largest series count per request that stays inside the workspace bound."""
    for batch in range(int(limit), 0, -1):
        if forecast_workspace_bytes(model, tokenizer, batch=batch, sample_count=sample_count,
                                    max_context=max_context, history=history) <= FORECAST_WORKSPACE_BOUND:
            return batch
    raise ValueError("A single series already exceeds the 1 GiB estimated workspace bound.")


def _prepared_storage_bytes(generation):
    """Count retained tensor allocations once, including full cache capacities."""
    storages = {}
    pending = [generation]
    while pending:
        value = pending.pop()
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (value.device, storage.data_ptr())
            storages[key] = max(storages.get(key, 0), storage.nbytes())
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
    return sum(storages.values())


def _fork_prefill(cache, sample_count):
    """Copy only initialized prefix rows into a fresh request's capacity buffers."""
    length = cache["length"]

    def fork_projection(projected):
        copied = {"length": projected["length"]}
        for key in ("key", "value"):
            old = projected[key]
            expanded = old.new_empty(old.shape[0] * sample_count, *old.shape[1:])
            expanded[:, :, :length] = old[:, :, :length].repeat_interleave(sample_count, dim=0)
            copied[key] = expanded
        return copied

    result = {"length": length, "layers": [fork_projection(layer) for layer in cache["layers"]]}
    old = cache["context"]
    result["context"] = old.new_empty(old.shape[0] * sample_count, *old.shape[1:])
    result["context"][:, :length] = old[:, :length].repeat_interleave(sample_count, dim=0)
    if "dependency" in cache:
        result["dependency"] = fork_projection(cache["dependency"])
    if "timeframe_ids" in cache:
        result["timeframe_ids"] = cache["timeframe_ids"].repeat_interleave(sample_count)
    return result


def auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, max_context, pred_len,
                              clip=5, T=1.0, top_k=0, top_p=0.99, sample_count=5,
                              verbose=False, seed=None, use_cache=False, *, _prepared=None):
    """Return raw [B,N,H,F]; append-only KV caching is explicitly opt-in."""
    if x.ndim != 3 or x.shape[-1] != 6:
        raise ValueError("x must have shape [B,L,6].")
    batch, history, _ = x.shape
    batch, history, pred_len, sample_count, max_context = _validate_request(
        batch, history, pred_len, sample_count, max_context, T, top_k, top_p)
    stamp_width = 6 if getattr(model, "timeframes", ()) else 5
    if x_stamp.shape != (batch, history, stamp_width) or y_stamp.shape != (batch, pred_len, stamp_width):
        raise ValueError("Timestamp feature shapes must match context, horizon and model conditioning.")
    if stamp_width == 6:
        model.validate_timeframe_stamps(x_stamp)
        model.validate_timeframe_stamps(y_stamp)
        if not torch.equal(x_stamp[:, 0, 5], y_stamp[:, 0, 5]):
            raise ValueError("Context and forecast timeframe identities must match")
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be finite and positive.")
    retained = 0 if _prepared is None else _prepared_storage_bytes(_prepared)
    if (forecast_workspace_bytes(model, tokenizer, batch=batch, sample_count=sample_count,
                                 max_context=max_context, history=history) + retained > FORECAST_WORKSPACE_BOUND):
        detail = " (including retained prepared tensors)" if _prepared is not None else ""
        raise ValueError(f"Forecast request{detail} exceeds the 1 GiB estimated workspace bound.")
    generator = torch.Generator(device=x.device if x.device.type != "mps" else "cpu").manual_seed(_request_seed(seed))
    with torch.no_grad():
        # Encoding and first prefill are identical across samples in eval mode.
        pre, post = (tokenizer.encode(x.clamp(-clip, clip), half=True)
                     if _prepared is None else _prepared["tokens"])
        initial_pre, initial_post = pre, post
        pre = pre.repeat_interleave(sample_count, dim=0)
        post = post.repeat_interleave(sample_count, dim=0)
        total = history + pred_len
        full_pre = pre.new_empty(batch * sample_count, total)
        full_post = post.new_empty(batch * sample_count, total)
        full_pre[:, :history], full_post[:, :history] = pre, post
        stamps = torch.cat([x_stamp, y_stamp], dim=1).repeat_interleave(sample_count, dim=0)
        cache = None
        cached = use_cache and getattr(model, "supports_kv_cache", False)
        cached_s2 = cached and getattr(model, "supports_s2_cache", False)
        for i in (trange(pred_len) if verbose else range(pred_len)):
            end = history + i
            start = max(0, end - max_context)
            if cached and i == 0:
                if _prepared is not None:
                    logits, original_cache = _prepared["prefill"]
                    cache = _fork_prefill(original_cache, sample_count)
                else:
                    logits, context, cache = model.decode_s1_cached(
                        initial_pre[:, start:], initial_post[:, start:], x_stamp[:, start:],
                        None, max_context)
                    if cached_s2:
                        cache["dependency"] = model.prepare_s2_cache(context, None, max_context)
                    if sample_count > 1:
                        cache = _fork_prefill(cache, sample_count)
                logits = logits.repeat_interleave(sample_count, dim=0)
                context = cache["context"][:, :cache["length"]]
            elif cached and end <= max_context:
                logits, context, cache = model.decode_s1_cached(
                    full_pre[:, end-1:end], full_post[:, end-1:end], stamps[:, end-1:end],
                    cache, max_context)
            else:
                # Dropping tokens changes all hidden states and RoPE origins.
                # Never trim/reuse KV once the context window slides.
                cache = None
                decode = getattr(model, "decode_s1_last", model.decode_s1)
                logits, context = decode(full_pre[:, start:end], full_post[:, start:end], stamps[:, start:end])
            sample_pre = sample_from_logits(logits[:, -1], T, top_k, top_p, generator=generator)
            if cached_s2 and cache is not None:
                logits_post, cache["dependency"] = model.decode_s2_cached(
                    context, sample_pre, cache["dependency"], max_context)
            else:
                logits_post = model.decode_s2(context, sample_pre)
            sample_post = sample_from_logits(logits_post[:, -1], T, top_k, top_p, generator=generator)
            full_pre[:, end] = sample_pre[:, 0]
            full_post[:, end] = sample_post[:, 0]
        if pred_len <= max_context:
            start = max(0, total - max_context)
            z = tokenizer.decode([full_pre[:, start:], full_post[:, start:]], half=True)[:, -pred_len:]
        else:
            z = None
            for i in range(pred_len):
                end = history + i + 1
                start = max(0, end - max_context)
                decoded = tokenizer.decode([full_pre[:, start:end], full_post[:, start:end]], half=True)
                if z is None:
                    z = decoded.new_empty(batch * sample_count, pred_len, decoded.shape[-1])
                z[:, i] = decoded[:, -1]
        return z.reshape(batch, sample_count, pred_len, z.shape[-1]).cpu().numpy()


def calc_time_stamps(x_timestamp):
    if isinstance(x_timestamp, pd.DatetimeIndex):
        x_timestamp = pd.Series(x_timestamp)
    time_df = pd.DataFrame()
    time_df['minute'] = x_timestamp.dt.minute
    time_df['hour'] = x_timestamp.dt.hour
    time_df['weekday'] = x_timestamp.dt.weekday
    time_df['day'] = x_timestamp.dt.day
    time_df['month'] = x_timestamp.dt.month
    return time_df


class KronosPredictor:

    def __init__(self, model, tokenizer, device=None, max_context=512, clip=5):
        require_pair(model, tokenizer)
        self.tokenizer = tokenizer
        self.model = model
        _validate_request(1, 1, 1, 1, max_context, 1.0, 0, 1.0)
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be finite and positive.")
        self.max_context = int(max_context)
        self.clip = float(clip)
        self.price_cols = ['open', 'high', 'low', 'close']
        self.vol_col = 'volume'
        self.amt_vol = 'amount'
        self.time_cols = ['minute', 'hour', 'weekday', 'day', 'month']
        
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                device = "cuda:0"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self._pinned_checkpoints = None

        self.tokenizer = self.tokenizer.to(self.device)
        self.model = self.model.to(self.device)

    def pin_checkpoint_identity(self):
        """Hash the current weights once for a batch of forecasts over immutable weights.

        The caller owns the invariant that no parameter changes while pinned.
        """
        self._pinned_checkpoints = {"model": self._checkpoint_identity(self.model),
                                    "tokenizer": self._checkpoint_identity(self.tokenizer)}
        return self._pinned_checkpoints

    def unpin_checkpoint_identity(self):
        self._pinned_checkpoints = None

    def generate(self, x, x_stamp, y_stamp, pred_len, T, top_k, top_p, sample_count, verbose,
                 seed=None, use_cache=False, *, _prepared=None):
        """Generate paths from five-column legacy or six-column conditioned stamps."""
        shape = np.shape(x)
        if len(shape) != 3 or shape[-1] != 6:
            raise ValueError("x must have shape [B,L,6].")
        batch, history, pred_len, sample_count, _ = _validate_request(
            shape[0], shape[1], pred_len, sample_count, self.max_context, T, top_k, top_p)
        stamp_width = 6 if getattr(self.model, "timeframes", ()) else 5
        if np.shape(x_stamp) != (batch, history, stamp_width) or np.shape(y_stamp) != (batch, pred_len, stamp_width):
            raise ValueError("Timestamp feature shapes must match context, horizon and model conditioning.")
        arrays = [np.asarray(a, dtype=np.float32) for a in (x, x_stamp, y_stamp)]
        if any(not np.isfinite(a).all() for a in arrays):
            raise ValueError("Inference input must be finite.")
        x_tensor, x_stamp_tensor, y_stamp_tensor = ([torch.from_numpy(a).to(self.device) for a in arrays]
            if _prepared is None else _prepared["tensors"])
        training_modes = [(module, module.training)
                          for root in (self.tokenizer, self.model) for module in root.modules()]
        try:
            self.tokenizer.eval()
            self.model.eval()
            return auto_regressive_inference(
                self.tokenizer, self.model, x_tensor, x_stamp_tensor, y_stamp_tensor,
                self.max_context, pred_len, self.clip, T, top_k, top_p, sample_count, verbose,
                seed=seed, use_cache=use_cache, **({} if _prepared is None else {"_prepared": _prepared}))
        finally:
            for module, training in training_modes:
                module.training = training

    def prepare(self, df, x_timestamp, y_timestamp, pred_len, *, use_cache=False,
                provenance=None, timeframe=None):
        """Snapshot an input for repeated draws over unchanged native weights/settings."""
        return self.prepare_batch([df], [x_timestamp], [y_timestamp], pred_len,
                                  use_cache=use_cache, provenance=provenance,
                                  timeframes=None if timeframe is None else [timeframe])

    def prepare_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, *,
                      use_cache=False, provenance=None, timeframes=None):
        """Reuse validation/encoding and optional prefill; no model is copied or locked."""
        from model.prepared import PreparedForecast
        return PreparedForecast(self, df_list, x_timestamp_list, y_timestamp_list, pred_len,
                                use_cache=use_cache, provenance=provenance, timeframes=timeframes)

    def _prepare_generation(self, inputs, use_cache):
        """Retain tokenizer output and optional cache prefill for an exact input."""
        batch, history, _ = inputs["x"].shape
        if forecast_workspace_bytes(self.model, self.tokenizer, batch=batch, sample_count=1,
                                    max_context=self.max_context, history=history) > FORECAST_WORKSPACE_BOUND:
            raise ValueError("Forecast request exceeds the 1 GiB estimated workspace bound.")
        tensors = [torch.from_numpy(inputs[key]).to(self.device) for key in ("x", "x_stamp", "y_stamp")]
        x, xs, _ = tensors
        training_modes = [(module, module.training)
                          for root in (self.tokenizer, self.model) for module in root.modules()]
        try:
            self.tokenizer.eval()
            self.model.eval()
            with torch.no_grad():
                tokens = self.tokenizer.encode(x.clamp(-self.clip, self.clip), half=True)
                result = {"tensors": tensors, "tokens": tokens}
                if use_cache:
                    logits, context, cache = self.model.decode_s1_cached(*tokens, xs, None, self.max_context)
                    cache["dependency"] = self.model.prepare_s2_cache(context, None, self.max_context)
                    result["prefill"] = logits, cache
                return result
        finally:
            for module, training in training_modes:
                module.training = training

    @staticmethod
    def _digest(value):
        encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _checkpoint_identity(module):
        if getattr(module, "backend", None) == "onnxruntime":
            return module.checkpoint_identity
        # Compute current weight identity, not a path/name or a possibly stale load label.
        digest = hashlib.sha256()
        for name, value in sorted(module.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
        identity = {"kind": "current_state_dict_sha256", "sha256": digest.hexdigest(),
                    "class": type(module).__qualname__}
        if getattr(module, "timeframes", ()):
            identity["conditioning"] = json.loads(module.conditioning_identity)
        return identity

    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9,
                sample_count=1, verbose=True, seed=None, use_cache=False, provenance=None, timeframe=None):
        """Forecast one series and return upstream's DataFrame.

        Columns open, high, low, close, volume, amount, indexed by ``y_timestamp``: the mean over the
        sample paths after OHLC repair. ``forecast`` takes the same arguments and returns the paths.
        """
        return self.forecast(df, x_timestamp, y_timestamp, pred_len, T, top_k, top_p, sample_count,
                             verbose, seed, use_cache, provenance, timeframe).mean_frame()

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len,
                      T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=True,
                      seed=None, use_cache=False, provenance=None, timeframes=None):
        """Forecast several series and return one upstream-shaped DataFrame per series (see ``predict``)."""
        result = self.forecast_batch(df_list, x_timestamp_list, y_timestamp_list, pred_len, T, top_k, top_p,
                                     sample_count, verbose, seed, use_cache, provenance, timeframes)
        return [result.mean_frame(index) for index in range(len(result.timestamps))]

    def forecast(self, df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9,
                 sample_count=1, verbose=True, seed=None, use_cache=False, provenance=None, timeframe=None):
        """Forecast B=1 as a ForecastResult; a conditioned model requires an exact supported timeframe."""
        return self.forecast_batch([df], [x_timestamp], [y_timestamp], pred_len, T, top_k,
                                   top_p, sample_count, verbose, seed, use_cache, provenance,
                                   None if timeframe is None else [timeframe])

    def _normalize_history(self, values):
        """Normalize one OHLCVA history using exactly the rows consumed by forecasting.

        Return float32 values, mean, population std, unclipped and clipped values.
        Internal diagnostics use this same path instead of duplicating the recipe.
        """
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != len(COLUMNS) or not len(values):
            raise ValueError("History must be nonempty [length, 6] OHLCVA values.")
        with np.errstate(over="ignore", invalid="ignore"):
            x = values[-self.max_context:].astype(np.float32)
            if not np.isfinite(x).all():
                raise ValueError("Input values exceed float32 inference range.")
            mean, std = x.mean(axis=0), x.std(axis=0)
            normalized = (x - mean) / (std + 1e-5)
        if not all(np.isfinite(value).all() for value in (mean, std, normalized)):
            raise ValueError("History normalization exceeds finite float32 range.")
        return x, mean, std, normalized, np.clip(normalized, -self.clip, self.clip)

    def forecast_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len,
                       T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=True,
                       seed=None, use_cache=False, provenance=None, timeframes=None):
        """Forecast [B,N,H,F] paths as a ForecastResult; conditioned models require one timeframe per series."""
        if not isinstance(use_cache, bool):
            raise ValueError("use_cache must be boolean.")
        seed = _request_seed(seed)
        inputs = self._prepare_forecast_inputs(df_list, x_timestamp_list, y_timestamp_list, pred_len,
                                              T, top_k, top_p, sample_count, provenance, timeframes)
        return self._forecast_prepared(inputs, T, top_k, top_p, sample_count, verbose, seed, use_cache)

    def _prepare_forecast_inputs(self, df_list, x_timestamp_list, y_timestamp_list, pred_len,
                                T=1.0, top_k=0, top_p=0.9, sample_count=1, provenance=None, timeframes=None):
        """Validate and snapshot only the input-dependent part of a forecast."""
        if not all(isinstance(v, (list, tuple)) for v in (df_list, x_timestamp_list, y_timestamp_list)):
            raise ValueError("df_list, x_timestamp_list, y_timestamp_list must be list or tuple types.")
        if not (len(df_list) == len(x_timestamp_list) == len(y_timestamp_list)) or not df_list:
            raise ValueError("Forecast batch lists must have consistent, nonzero lengths.")
        supported = getattr(self.model, "timeframes", ())
        if supported:
            if not isinstance(timeframes, (list, tuple)) or len(timeframes) != len(df_list):
                raise ValueError("Conditioned prediction requires one timeframe name per series")
            for name in timeframes:
                timeframe_id(name)
                if name not in supported:
                    raise ValueError(f"Timeframe {name!r} is not supported by this conditioned model")
        elif timeframes is not None:
            raise ValueError("Legacy model does not accept timeframe conditioning")
        declared = {} if provenance is None else provenance
        if not isinstance(declared, dict):
            raise ValueError("provenance must be a JSON-safe dictionary.")
        declared = json.loads(json.dumps(declared, allow_nan=False))
        if not all(isinstance(df, pd.DataFrame) for df in df_list):
            raise ValueError("Input must be a pandas DataFrame.")
        x_list, xs_list, ys_list, means, stds, timestamps, series = [], [], [], [], [], [], []
        lengths = [len(df) for df in df_list]
        if len(set(lengths)) != 1:
            raise ValueError(f"Parallel prediction requires consistent historical lengths, got: {lengths}")
        # Rows older than the last max_context are never consumed (see the loop below).
        history = min(lengths[0], self.max_context)
        _validate_request(len(df_list), history, pred_len, sample_count, self.max_context, T, top_k, top_p)
        pred_len, sample_count = int(pred_len), int(sample_count)
        for i, (source, xt, yt) in enumerate(zip(df_list, x_timestamp_list, y_timestamp_list)):
            if not source.columns.is_unique or not all(col in source.columns for col in self.price_cols):
                raise ValueError(f"Price columns {self.price_cols} not found or duplicated in DataFrame.")
            if len(source) != len(xt):
                raise ValueError("Input DataFrame must contain the same number of rows as x_timestamp; pass only historical context rows.")
            if len(yt) != pred_len:
                raise ValueError(f"y_timestamp length should equal pred_len={pred_len}, got {len(yt)}.")
            xt, yt = pd.DatetimeIndex(xt), pd.DatetimeIndex(yt)
            if any(t.hasnans or not t.is_unique or not t.is_monotonic_increasing for t in (xt, yt)):
                raise ValueError("Timestamps must be finite, unique and increasing.")
            if str(xt.tz) != str(yt.tz) or yt[0] <= xt[-1]:
                raise ValueError("Forecast timestamps must follow context with the same timezone.")
            if len(source) > self.max_context:
                # Only the rows the predictor attends to are consumed: the normalisation statistics and the
                # tokenizer would otherwise read older rows that the predictor cannot see.
                source, xt = source.iloc[-self.max_context:], xt[-self.max_context:]
            df = source.copy()
            imputed = []
            if self.vol_col not in df:
                df[self.vol_col] = 0.0
                imputed.append("volume=zeros")
            if self.amt_vol not in df:
                df[self.amt_vol] = df[self.vol_col] * df[self.price_cols].mean(axis=1)
                imputed.append("amount=volume*mean_ohlc")
            source_values = df[list(COLUMNS)].to_numpy(dtype=np.float64)
            if not np.isfinite(source_values).all():
                raise ValueError("Input DataFrame contains NaN or infinite price/volume values.")
            x, mean, std, _, norm = self._normalize_history(source_values)
            normalization = {"mean": mean.tolist(), "std": std.tolist(), "epsilon": 1e-5,
                             "clip": self.clip, "dtype": "float32", "ddof": 0}
            history_iso, future_iso = [t.isoformat() for t in xt], [t.isoformat() for t in yt]
            data = {"columns": list(COLUMNS), "dtypes": [str(df[c].dtype) for c in COLUMNS],
                    "values": {c: df[c].tolist() for c in COLUMNS}, "imputed": imputed}
            series.append({
                "data_sha256": self._digest(data),
                "consumed_float32_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
                "normalized_float32_sha256": hashlib.sha256(norm.astype("<f4").tobytes()).hexdigest(),
                "context_timestamps": history_iso, "forecast_timestamps": future_iso,
                "timestamp_sha256": self._digest({"context": history_iso, "forecast": future_iso, "timezone": str(xt.tz)}),
                "timezone": str(xt.tz), "imputed": imputed,
                "normalization": normalization, "normalization_sha256": self._digest(normalization),
            })
            x_list.append(norm)
            context_stamp = calc_time_stamps(pd.Series(xt))
            future_stamp = calc_time_stamps(pd.Series(yt))
            if supported:
                identity = timeframe_id(timeframes[i])
                context_stamp["timeframe_id"] = identity
                future_stamp["timeframe_id"] = identity
                series[-1]["timeframe"] = timeframes[i]
                series[-1]["timeframe_id"] = identity
            xs_list.append(context_stamp.to_numpy(dtype=np.float32))
            ys_list.append(future_stamp.to_numpy(dtype=np.float32))
            means.append(mean)
            stds.append(std)
            timestamps.append(yt.copy(deep=True))
        return {"x": np.stack(x_list), "x_stamp": np.stack(xs_list), "y_stamp": np.stack(ys_list),
                "means": np.stack(means), "stds": np.stack(stds), "timestamps": tuple(timestamps),
                "series": series, "declared": declared, "timeframes": None if timeframes is None else tuple(timeframes),
                "pred_len": pred_len}

    def _forecast_prepared(self, inputs, T, top_k, top_p, sample_count, verbose, seed, use_cache, *, generation=None, identities=None):
        """Forecast one validated input snapshot, optionally reusing an input encoding."""
        pred_len = inputs["pred_len"]
        batch, history, _ = inputs["x"].shape
        _validate_request(batch, history, pred_len, sample_count, self.max_context, T, top_k, top_p)
        seed = _request_seed(seed)
        identities = identities or self._pinned_checkpoints or {"model": self._checkpoint_identity(self.model),
                                                               "tokenizer": self._checkpoint_identity(self.tokenizer)}
        paths = self.generate(inputs["x"], inputs["x_stamp"], inputs["y_stamp"], pred_len,
                              T, top_k, top_p, sample_count, verbose, seed, use_cache, **({} if generation is None else {"_prepared": generation}))
        raw = paths * (inputs["stds"][:, None, None, :] + 1e-5) + inputs["means"][:, None, None, :]
        cached = use_cache and bool(getattr(self.model, "supports_kv_cache", False))
        declared = inputs["declared"]
        metadata = {
            "series": inputs["series"], "checkpoints": identities, "declared_provenance": declared,
            "calendar": declared.get("calendar", "unknown"),
            "instrument": declared.get("instrument", "unknown"),
            "calendar_instrument_source": "caller-declared, not verified",
            "sampling": {"seed": seed, "generator": "cpu" if torch.device(self.device).type == "mps" else str(self.device),
                         "T": float(T), "top_k": int(top_k), "top_p": float(top_p),
                         "sample_count": int(sample_count), "order": "step,s1/s2,batch,sample"},
            "backend": getattr(self.model, "backend", "torch"),
            "execution_provider": getattr(self.model, "execution_provider", None),
            "cache": {"requested": use_cache, "used": cached, "shared_prefill": cached,
                      "dependency_kv": cached and bool(getattr(self.model, "supports_s2_cache", False)),
                      "append_steps": max(0, min(pred_len - 1, self.max_context - history)) if cached else 0,
                      "oracle_steps": max(0, pred_len - max(1, self.max_context - history + 1)) if cached else pred_len,
                      "policy": "append-only; full oracle recomputation after context slides"},
            "max_context": self.max_context,
            "raw_quantiles": "uncalibrated",
            "repair": "per-path high=max(high,open,close); low=min(low,open,close); volume/amount=max(value,0)",
        }
        supported = getattr(self.model, "timeframes", ())
        if supported:
            metadata["conditioning"] = {
                "kind": "additive_timeframe_embedding", "registry": dict(TIMEFRAME_IDS),
                "supported_timeframes": list(supported), "timeframes": list(inputs["timeframes"]),
                "joint_context_fusion": False,
            }
        timestamps = tuple(index.copy(deep=True) for index in inputs["timestamps"])
        return ForecastResult(raw, enforce_ohlc_invariants(raw), timestamps, metadata)

