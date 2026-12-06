import math

from einops import rearrange, reduce
import torch
import torch.nn as nn
from torch.autograd import Function
import torch.nn.functional as F


class DifferentiableEntropyFunction(Function):
    @staticmethod
    def forward(ctx, zq, basis, K, eps):
        zb = (zq + 1) / 2
        zi = ((zb * basis).sum(-1)).to(torch.int64)
        cnt = torch.scatter_reduce(torch.zeros(2 ** K, device=zq.device, dtype=zq.dtype),
                                   0,
                                   zi.flatten(),
                                   torch.ones_like(zi.flatten()).to(zq.dtype),
                                   'sum')
        prob = (cnt + eps) / (cnt + eps).sum()
        H = -(prob * torch.log(prob)).sum()
        ctx.save_for_backward(zq, zi, prob)
        ctx.K = K
        return H

    @staticmethod
    def backward(ctx, grad_output):
        zq, zi, prob = ctx.saved_tensors
        grad_array = -grad_output * (torch.log(prob) + 1) / zi.numel() / ctx.K
        reord_grad = grad_array[zi.flatten()].reshape(zi.shape)
        grad_input = reord_grad.unsqueeze(-1) * zq
        return grad_input, None, None, None


def codebook_entropy(zq, basis, K, eps=1e-4):
    return DifferentiableEntropyFunction.apply(zq, basis, K, eps)


class BinarySphericalQuantizer(nn.Module):
    def __init__(self, embed_dim, beta, gamma0, gamma, zeta,
                 input_format='bchw',
                 soft_entropy=True, group_size=9,
                 persample_entropy_compute='analytical',
                 cb_entropy_compute='group',
                 l2_norm=True,
                 inv_temperature=1):
        """
        Paper link: https://arxiv.org/pdf/2406.07548.pdf
        Here we use the official implementation of the BinarySphericalQuantizer.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.beta = beta  # loss weight for commit loss
        self.gamma0 = gamma0  # loss weight for entropy penalty
        self.gamma = gamma  # loss weight for entropy penalty
        self.zeta = zeta  # loss weight for entire entropy penalty
        self.input_format = input_format
        assert self.embed_dim % group_size == 0, "embed_dim must be divisible by group_size"
        self.num_groups = self.embed_dim // group_size
        self.group_size = group_size
        assert persample_entropy_compute in ['group', 'analytical'], "persample_entropy_compute must be either 'group' or 'analytical'"
        assert cb_entropy_compute in ['group', 'nce'], "cb_entropy_compute must be either 'group' or 'nce'"
        self.persample_entropy_compute = persample_entropy_compute
        self.cb_entropy_compute = cb_entropy_compute
        self.l2_norm = l2_norm
        self.inv_temperature = inv_temperature

        self.register_buffer('basis', 2 ** torch.arange(embed_dim - 1, -1, -1))
        self.register_buffer('group_basis', 2 ** torch.arange(group_size - 1, -1, -1))

        self.num_dimensions = 2 ** embed_dim
        self.bits_per_index = embed_dim

        # we only need to keep the codebook portion up to the group size
        # because we approximate the H loss with this subcode
        group_codes = torch.arange(2 ** self.group_size)
        group_codebook = self.indexes_to_codes(group_codes).float()[:, -group_size:]
        self.register_buffer('group_codebook', group_codebook, persistent=False)

        self.soft_entropy = soft_entropy  # soft_entropy: Sec 3.2 of https://arxiv.org/pdf/1911.05894.pdf

    def quantize(self, z):
        assert z.shape[-1] == self.embed_dim, f"Expected {self.embed_dim} dimensions, got {z.shape[-1]}"

        zhat = torch.where(z > 0,
                           torch.tensor(1, dtype=z.dtype, device=z.device),
                           torch.tensor(-1, dtype=z.dtype, device=z.device))
        return z + (zhat - z).detach()

    def forward(self, z, collect_metrics=True):
        is_bchw = self.input_format == 'bchw'
        if is_bchw:
            z = rearrange(z, 'b c h w -> b h w c')
        zq = self.quantize(z)
        if collect_metrics:
            metric_codes = zq
            indices = self.codes_to_indexes(metric_codes.detach())
            group_indices = self.codes_to_group_indexes(metric_codes.detach())

        q_scale = 1. / (self.embed_dim ** 0.5) if self.l2_norm else 1.

        zq = zq * q_scale

        if not collect_metrics:
            if is_bchw:
                zq = rearrange(zq, 'b h w c -> b c h w')
            return zq, zq.new_zeros(()), {}
        if not self.training:
            used_codes = torch.unique(indices, return_counts=False)
        else:
            used_codes = None

        if self.soft_entropy:
            persample_entropy, cb_entropy, avg_prob = self.soft_entropy_loss(z)
            entropy_penalty = self.gamma0 * persample_entropy - self.gamma * cb_entropy
        else:
            zb_by_sample = ((metric_codes + 1) / 2).reshape(z.shape[0], -1, z.shape[-1]).to(torch.float32)
            persample_entropy = self.get_hard_per_sample_entropy(zb_by_sample)
            cb_entropy = codebook_entropy(metric_codes, self.basis, self.embed_dim)
            positive_prob = zb_by_sample.mean(dim=(0, 1))
            avg_prob = torch.stack([1 - positive_prob, positive_prob], dim=-1)
            entropy_penalty = self.gamma0 * persample_entropy - self.gamma * cb_entropy

        # commit loss
        commit_loss = self.beta * torch.mean(((zq.detach() - z) ** 2).sum(dim=-1))

        if is_bchw:
            zq = rearrange(zq, 'b h w c -> b c h w')

        return (
            zq,
            commit_loss + self.zeta * entropy_penalty / self.inv_temperature,
            {"H": cb_entropy, "used_codes": used_codes, "indices": indices, "group_indices": group_indices,
             "avg_prob": avg_prob}
        )

    def soft_entropy_loss(self, z):
        # if we divide the code in subgroups of size group_size, the codebook will be of size 2 ** group_size
        # the sub-code is the last group_size bits of the full code
        group_code_book = self.group_codebook / (self.embed_dim ** 0.5 if self.l2_norm else 1)
        divided_z = rearrange(z, '... (g c) -> ... g c', c=self.group_size)

        # we calculate the distance between the divided_z and the codebook for each subgroup
        distance = - 2 * torch.einsum('... g c, d c ->... g d', divided_z, group_code_book)
        prob = (-distance * self.inv_temperature).softmax(dim=-1)
        if self.persample_entropy_compute == 'analytical':
            if self.l2_norm:
                p = torch.sigmoid(-4 * z / (self.embed_dim ** 0.5) * self.inv_temperature)
            else:
                p = torch.sigmoid(-4 * z * self.inv_temperature)
            prob = torch.stack([p, 1 - p], dim=-1)
            per_sample_entropy = self.get_entropy(prob, dim=-1, normalize=False).sum(dim=-1).mean()
        else:
            per_sample_entropy = self.get_entropy(prob, dim=-1, normalize=False).sum(dim=-1).mean()

        # macro average of the probability of each subgroup
        avg_prob = reduce(prob, '... g d ->g d', 'mean')
        codebook_entropy = self.get_entropy(avg_prob, dim=-1, normalize=False)

        # the approximation of the entropy is the sum of the entropy of each subgroup
        return per_sample_entropy, codebook_entropy.sum(), avg_prob

    def get_hard_per_sample_entropy(self, zb_by_sample):
        probs_per_dim = zb_by_sample.sum(1) / zb_by_sample.shape[1]
        persample_entropy = - probs_per_dim * torch.log(probs_per_dim + 1e-8) - (1 - probs_per_dim) * torch.log(1 - probs_per_dim + 1e-8)
        persample_entropy = persample_entropy.sum(-1)
        return persample_entropy.mean()

    def codes_to_indexes(self, zhat):
        """Converts a `code` to an index in the codebook.
        Args:
            zhat: A tensor of shape (B, ..., C) containing the codes. must be in {-1, 1}
        """
        assert zhat.shape[-1] == self.embed_dim, f"Expected {self.embed_dim} dimensions, got {zhat.shape[-1]}"
        return ((zhat + 1) / 2 * self.basis).sum(axis=-1).to(torch.int64)

    def codes_to_group_indexes(self, zhat):
        """Converts a `code` to a list of indexes (in groups) in the codebook.
        Args:
            zhat: A tensor of shape (B, ..., C) containing the codes. must be in {-1, 1}
        """
        zhat_in_group = rearrange(zhat, 'b ... (g c) -> b ... g c', c=self.group_size)
        return ((zhat_in_group + 1) / 2 * self.group_basis).sum(axis=-1).to(torch.int64)

    def indexes_to_codes(self, indices):
        """Inverse of `indexes_to_codes`."""
        indices = indices.unsqueeze(-1)
        codes_non_centered = torch.remainder(
            torch.floor_divide(indices, self.basis), 2
        )
        return codes_non_centered * 2 - 1

    def group_indexes_to_codes(self, group_indices):
        """Inverse of `group_indexes_to_codes`."""
        group_indices = group_indices.unsqueeze(-1)
        codes_non_centered = torch.remainder(
            torch.floor_divide(group_indices, self.group_basis), 2
        )
        codes_non_centered = rearrange(codes_non_centered, 'b ... g c -> b ... (g c)')
        return codes_non_centered * 2 - 1

    def get_entropy(self, count, dim=-1, eps=1e-4, normalize=True):
        if normalize:
            probs = (count + eps) / (count + eps).sum(dim=dim, keepdim=True)
        else:
            probs = count
        H = -(probs * torch.log(probs + 1e-8)).sum(dim=dim)
        return H

    def get_group_codebook_entry(self, group_indices):
        z_q = self.group_indexes_to_codes(group_indices)
        q_scale = 1. / (self.embed_dim ** 0.5) if self.l2_norm else 1.
        z_q = z_q * q_scale
        if self.input_format == 'bchw':
            if z_q.ndim == 4:
                z_q = rearrange(z_q, 'b h w c -> b c h w')
            else:
                h = w = int(z_q.shape[1] ** 0.5)
                assert h * w == z_q.shape[1], 'Invalid sequence length'
                z_q = rearrange(z_q, 'b (h w) c -> b c h w', h=h)
        return z_q

    def get_codebook_entry(self, indices):
        z_q = self.indexes_to_codes(indices)
        q_scale = 1. / (self.embed_dim ** 0.5) if self.l2_norm else 1.
        z_q = z_q * q_scale
        if self.input_format == 'bchw':
            if z_q.ndim == 4:
                z_q = rearrange(z_q, 'b h w c -> b c h w')
            else:
                h = w = int(z_q.shape[1] ** 0.5)
                assert h * w == z_q.shape[1], 'Invalid sequence length'
                z_q = rearrange(z_q, 'b (h w) c -> b c h w', h=h)
        return z_q


class BSQuantizer(nn.Module):

    def __init__(self, s1_bits, s2_bits, beta, gamma0, gamma, zeta, group_size):
        super().__init__()
        self.codebook_dim = s1_bits + s2_bits
        self.s1_bits = s1_bits
        self.s2_bits = s2_bits
        self.bsq = BinarySphericalQuantizer(
            self.codebook_dim, beta, gamma0, gamma, zeta,
            input_format='blc', group_size=group_size,
        )

    def bits_to_indices(self, bits):
        bits = (bits >= 0).to(torch.long)
        indices = 2 ** torch.arange(
            0,
            bits.shape[-1],
            1,
            dtype=torch.long,
            device=bits.device,
        )
        return (bits * indices).sum(-1)

    def forward(self, z, half=False, collect_metrics=True):
        z = F.normalize(z, dim=-1)
        quantized, bsq_loss, metrics = self.bsq(z, collect_metrics=collect_metrics)
        if half:
            q_pre = quantized[:, :, :self.s1_bits]
            q_post = quantized[:, :, self.s1_bits:]
            z_indices = [self.bits_to_indices(q_pre), self.bits_to_indices(q_post)]
        else:
            z_indices = self.bits_to_indices(quantized)
        return bsq_loss, quantized, z_indices


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class FeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, ffn_dropout_p=0.0):
        super().__init__()

        self.w1 = nn.Linear(d_model, ff_dim, bias=False)
        self.w3 = nn.Linear(d_model, ff_dim, bias=False)
        self.w2 = nn.Linear(ff_dim, d_model, bias=False)
        self.ffn_dropout = nn.Dropout(ffn_dropout_p)

    def forward(self, x):
        return self.ffn_dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self.signed_sin_cached = None

    def _apply(self, fn, recurse=True):
        # Keep frequencies in FP32 even when model weights use reduced precision.
        inv_freq = self.inv_freq
        super()._apply(fn, recurse=recurse)
        self.inv_freq = inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self.signed_sin_cached = None
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Loaded frequencies replace the ones the cached tables were built from.
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self.signed_sin_cached = None

    def _tables(self, x, seq_len):
        """Rows [0, seq_len) of the cos table, the sin table and the sin table with its first half negated."""
        # Tables are built in locals, stored before their key, checked for their length when read, and
        # the caller gets the tables of its own length even if another caller rebuilt the cache meanwhile.
        # A row depends only on its position, so the leading rows of a longer table equal a shorter table;
        # the tables grow geometrically, so a sequence that grows by one step at a time rarely rebuilds them.
        tables = (self.cos_cached, self.sin_cached, self.signed_sin_cached)
        if any(table is None or table.device != x.device or table.shape[-2] < seq_len for table in tables):
            cos = tables[0]
            length = seq_len if cos is None or cos.device != x.device else max(seq_len, 2 * cos.shape[-2])
            # Explicit FP32 phases avoid autocast/low-precision position rounding.
            with torch.autocast(device_type=x.device.type, enabled=False):
                t = torch.arange(length, device=x.device, dtype=torch.float32)
                freqs = torch.outer(t, self.inv_freq.to(device=x.device, dtype=torch.float32))
                emb = torch.cat((freqs, freqs), dim=-1)
                cos, sin = emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]
                half = freqs.shape[-1]
                signed_sin = torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)
            tables = (cos, sin, signed_sin)
            self.cos_cached, self.sin_cached, self.signed_sin_cached = tables
            self.seq_len_cached = length
        return tuple(table if table.shape[-2] == seq_len else table[..., :seq_len, :] for table in tables)

    def _update_cos_sin_cache(self, x, seq_len):
        cos, sin, _ = self._tables(x, seq_len)
        return cos, sin

    def rotate(self, x, cos, signed_sin):
        """x * cos + rotate_half(x) * sin, with rotate_half(x) = cat(-x2, x1).

        cat(x2, x1) * signed_sin gives the same values: negating one factor of a product negates the
        rounded product exactly, so the negation moves from x to the table without a kernel per call.
        """
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat((x2, x1), dim=-1) * signed_sin

    def forward(self, q, k):
        q_len, k_len = q.shape[-2], k.shape[-2]
        if q_len > k_len:
            raise ValueError("RoPE query length must not exceed key length.")
        cos, _, signed_sin = self._tables(q, k_len)
        # Cross-attention queries represent the suffix of the key context.
        return (
            self.rotate(q, cos[..., k_len - q_len:, :].to(q.dtype), signed_sin[..., k_len - q_len:, :].to(q.dtype)),
            self.rotate(k, cos.to(k.dtype), signed_sin.to(k.dtype)),
        )


def _expand_key_padding_allow_mask(key_padding_mask, n_heads, q_len):
    """Convert a True-is-padding mask into an SDPA True-is-allowed mask."""
    key_allowed = ~key_padding_mask.to(torch.bool)
    return key_allowed.unsqueeze(1).unsqueeze(2).expand(-1, n_heads, q_len, -1)


def _causal_allow_mask(q_len, k_len, device):
    """Create an aligned causal allow-mask for self/cross attention.

    When q_len < k_len, query positions are aligned with the last q_len key
    positions. This lets one-step decoding attend to the full available context
    while still matching causal training semantics.
    """
    query_start = k_len - q_len
    query_positions = torch.arange(q_len, device=device).unsqueeze(1) + query_start
    key_positions = torch.arange(k_len, device=device).unsqueeze(0)
    return key_positions <= query_positions


def _all_visible_mask_droppable(q, dropout_p):
    """Whether a mask that lets every query see every key can be left out with an unchanged result.

    In float32 without dropout, scaled_dot_product_attention keeps the same backend without the mask and
    a zero bias leaves every score unchanged; in half precision CUDA could switch to another kernel.
    """
    return q.dtype == torch.float32 and dropout_p == 0.0


class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout_p=0.0, resid_dropout_p=0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rotary = RotaryPositionalEmbedding(self.head_dim)
        self.attn_dropout_p = attn_dropout_p
        self.resid_dropout = nn.Dropout(resid_dropout_p)

    def forward(self, x, key_padding_mask=None):
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k)

        if key_padding_mask is not None:
            causal_mask = _causal_allow_mask(seq_len, seq_len, x.device).unsqueeze(0).unsqueeze(0)
            padding_mask = _expand_key_padding_allow_mask(key_padding_mask, self.n_heads, seq_len)
            attn_mask = causal_mask & padding_mask
            is_causal = False
        else:
            attn_mask = None
            is_causal = True

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=is_causal
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(attn_output))

    def forward_cached(self, x, cache, capacity):
        """Append position-rotated keys/values to a request-owned, non-sliding cache."""
        if self.training:
            raise ValueError("KV caching requires eval mode.")
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        if cache is None:
            cache = {
                "key": k.new_empty(batch, self.n_heads, capacity, self.head_dim),
                "value": v.new_empty(batch, self.n_heads, capacity, self.head_dim),
                "length": 0,
            }
        start = cache["length"]
        end = start + length
        if end > capacity:
            raise ValueError("KV cache cannot slide; recompute the context oracle.")
        # Rotate only the appended rows at their absolute positions.
        cos, _, signed_sin = self.rotary._tables(q, end)
        cos, signed_sin = cos[..., start:end, :].to(q.dtype), signed_sin[..., start:end, :].to(q.dtype)
        q = self.rotary.rotate(q, cos, signed_sin)
        k = self.rotary.rotate(k, cos, signed_sin)
        cache["key"][:, :, start:end] = k
        cache["value"][:, :, start:end] = v
        cache["length"] = end
        # A single appended row is the last position and sees every cached key.
        if start == 0 or (length == 1 and _all_visible_mask_droppable(q, 0.0)):
            mask = None
        else:
            mask = _causal_allow_mask(length, end, x.device)
        out = F.scaled_dot_product_attention(
            q, cache["key"][:, :, :end], cache["value"][:, :, :end],
            attn_mask=mask, dropout_p=0.0, is_causal=start == 0,
        )
        out = out.transpose(1, 2).contiguous().view(batch, length, self.d_model)
        return self.out_proj(out), cache


class MultiHeadCrossAttentionWithRoPE(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout_p=0.0, resid_dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rotary = RotaryPositionalEmbedding(self.head_dim)
        self.attn_dropout_p = attn_dropout_p
        self.resid_dropout = nn.Dropout(resid_dropout)

    def forward(self, query, key, value, key_padding_mask=None):
        batch_size, q_len, _ = query.shape
        _, seq_len, _ = key.shape

        q = self.q_proj(query).view(batch_size, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k)

        dropout_p = self.attn_dropout_p if self.training else 0.0
        if q_len == 1 and key_padding_mask is None and _all_visible_mask_droppable(q, dropout_p):
            # The only query is the last position and sees every key.
            attn_mask = None
        else:
            causal_mask = _causal_allow_mask(q_len, seq_len, query.device).unsqueeze(0).unsqueeze(0)
            causal_mask = causal_mask.expand(batch_size, self.n_heads, q_len, seq_len)
            if key_padding_mask is not None:
                padding_mask = _expand_key_padding_allow_mask(key_padding_mask, self.n_heads, q_len)
                attn_mask = causal_mask & padding_mask
            else:
                attn_mask = causal_mask

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        return self.resid_dropout(self.out_proj(attn_output))

    def cache_context(self, context, cache, capacity):
        """Project only new rows of an unchanged, append-only hidden context.

The caller owns this cache and must discard it whenever the context slides,
normalization changes or the model changes. Keys retain their absolute rotary
positions within this request; dropping an old key is not a valid slide.
"""
        if self.training:
            raise ValueError("Cross-attention caching requires eval mode.")
        batch, end, width = context.shape
        if width != self.d_model or end > capacity or end < 1:
            raise ValueError("Cross-attention context exceeds its cache capacity or has invalid shape.")
        start = 0 if cache is None else cache["length"]
        if start > end:
            raise ValueError("Cross-attention cache cannot slide; recompute the context oracle.")
        if cache is not None and (cache["key"].shape != (batch, self.n_heads, capacity, self.head_dim)
                                  or cache["key"].device != context.device):
            raise ValueError("Cross-attention cache shape or device changed.")
        if start < end:
            added = context[:, start:end]
            key = self.k_proj(added).view(batch, end - start, self.n_heads, self.head_dim).transpose(1, 2)
            value = self.v_proj(added).view(batch, end - start, self.n_heads, self.head_dim).transpose(1, 2)
            if cache is None:
                cache = {"key": key.new_empty(batch, self.n_heads, capacity, self.head_dim),
                         "value": value.new_empty(batch, self.n_heads, capacity, self.head_dim), "length": 0}
            elif key.dtype != cache["key"].dtype:
                raise ValueError("Cross-attention cache precision changed.")
            cos, _, signed_sin = self.rotary._tables(key, end)
            key = self.rotary.rotate(key, cos[..., start:end, :].to(key.dtype),
                                     signed_sin[..., start:end, :].to(key.dtype))
            cache["key"][:, :, start:end] = key
            cache["value"][:, :, start:end] = value
            cache["length"] = end
        return cache

    def forward_cached(self, query, context, cache, capacity):
        """Suffix cross-attention using request-owned projected context rows."""
        cache = self.cache_context(context, cache, capacity)
        batch, q_len, _ = query.shape
        end = cache["length"]
        if not 0 < q_len <= end or batch != context.shape[0]:
            raise ValueError("Cross-attention queries must be a nonempty context suffix.")
        q = self.q_proj(query).view(batch, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        if q.dtype != cache["key"].dtype:
            raise ValueError("Cross-attention cache precision changed.")
        cos, _, signed_sin = self.rotary._tables(q, end)
        q = self.rotary.rotate(q, cos[..., end - q_len:end, :].to(q.dtype),
                              signed_sin[..., end - q_len:end, :].to(q.dtype))
        mask = None if q_len == 1 and _all_visible_mask_droppable(q, 0.0) else _causal_allow_mask(q_len, end, q.device)
        out = F.scaled_dot_product_attention(q, cache["key"][:, :, :end], cache["value"][:, :, :end],
                                            attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        return self.out_proj(out), cache


class HierarchicalEmbedding(nn.Module):
    def __init__(self, s1_bits, s2_bits, d_model=256):
        super().__init__()
        self.s1_bits = s1_bits
        self.s2_bits = s2_bits

        vocab_s1 = 2 ** s1_bits
        vocab_s2 = 2 ** s2_bits

        self.emb_s1 = nn.Embedding(vocab_s1, d_model)
        self.emb_s2 = nn.Embedding(vocab_s2, d_model)
        self.d_model = d_model
        self.fusion_proj = nn.Linear(d_model * 2, d_model)

        nn.init.normal_(self.emb_s1.weight, mean=0, std=d_model ** -0.5)
        nn.init.normal_(self.emb_s2.weight, mean=0, std=d_model ** -0.5)

    def split_token(self, token_ids: torch.Tensor, s2_bits: int):
        """Inputs:
            token_ids (torch.Tensor): Composite token IDs of shape [batch_size, seq_len] or [N], each in range [0, 2^(s1_bits + s2_bits) - 1].
            s2_bits (int): Number of low bits used for the fine token (s2).
        """
        assert isinstance(s2_bits, int) and s2_bits > 0, "s2_bits must be a positive integer"

        t = token_ids.long()
        mask = (1 << s2_bits) - 1
        s2_ids = t & mask           # extract low bits
        s1_ids = t >> s2_bits       # extract high bits
        return s1_ids, s2_ids

    def forward(self, token_ids):
        """Inputs:
        token_ids:
            - tuple or list: (s1_ids, s2_ids), each of shape [batch_size, seq_len], or
            - torch.Tensor: composite token IDs of shape [batch_size, seq_len], which will be split into (s1_ids, s2_ids) internally.
        Output: [batch_size, seq_len, d_model]
        """
        if isinstance(token_ids, tuple) or isinstance(token_ids, list):
            s1_ids, s2_ids = token_ids
        else:
            s1_ids, s2_ids = self.split_token(token_ids, self.s2_bits)
        s1_emb = self.emb_s1(s1_ids) * math.sqrt(self.d_model)
        s2_emb = self.emb_s2(s2_ids) * math.sqrt(self.d_model)
        return self.fusion_proj(torch.cat([s1_emb, s2_emb], dim=-1))


class DependencyAwareLayer(nn.Module):
    def __init__(self, d_model, n_heads=4, attn_dropout_p=0.0, resid_dropout=0.0):
        super().__init__()
        self.cross_attn = MultiHeadCrossAttentionWithRoPE(d_model, n_heads, attn_dropout_p, resid_dropout)
        self.norm = RMSNorm(d_model)

    def forward(self, hidden_states, sibling_embed, key_padding_mask=None):
        """hidden_states: [batch, seq_len, d_model]
        sibling_embed: Embedding from another subtoken
        """
        attn_out = self.cross_attn(
            query=sibling_embed,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask
        )
        return self.norm(hidden_states[:, -sibling_embed.shape[1]:, :] + attn_out)

    def forward_cached(self, hidden_states, sibling_embed, cache, capacity):
        attn_out, cache = self.cross_attn.forward_cached(sibling_embed, hidden_states, cache, capacity)
        return self.norm(hidden_states[:, -sibling_embed.shape[1]:, :] + attn_out), cache


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim=1024, ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttentionWithRoPE(d_model, n_heads, attn_dropout_p, resid_dropout_p)
        self.norm2 = RMSNorm(d_model)
        self.ffn = FeedForward(d_model, ff_dim, ffn_dropout_p)

    def forward(self, x, key_padding_mask=None):
        residual = x
        x = self.norm1(x)
        attn_out = self.self_attn(x, key_padding_mask=key_padding_mask)
        x = residual + attn_out

        residual = x
        x = self.norm2(x)
        ffn_out = self.ffn(x)
        x = residual + ffn_out
        return x

    def forward_cached(self, x, cache, capacity):
        attn, cache = self.self_attn.forward_cached(self.norm1(x), cache, capacity)
        x = x + attn
        return x + self.ffn(self.norm2(x)), cache


class DualHead(nn.Module):
    def __init__(self, s1_bits, s2_bits, d_model):
        super().__init__()
        self.vocab_s1 = 2 ** s1_bits
        self.vocab_s2 = 2 ** s2_bits
        self.proj_s1 = nn.Linear(d_model, self.vocab_s1)
        self.proj_s2 = nn.Linear(d_model, self.vocab_s2)

    def compute_loss(self, s1_logits, s2_logits, s1_targets, s2_targets, padding_mask=None):
        if padding_mask is not None:
            valid_mask = (padding_mask == 0)
            s1_logits = s1_logits[valid_mask]
            s2_logits = s2_logits[valid_mask]
            s1_targets = s1_targets[valid_mask]
            s2_targets = s2_targets[valid_mask]
            ce_s1 = F.cross_entropy(s1_logits, s1_targets)
            ce_s2 = F.cross_entropy(s2_logits, s2_targets)
        else:
            ce_s1 = F.cross_entropy(s1_logits.reshape(-1, self.vocab_s1), s1_targets.reshape(-1))
            ce_s2 = F.cross_entropy(s2_logits.reshape(-1, self.vocab_s2), s2_targets.reshape(-1))
        ce_loss = (ce_s1 + ce_s2) / 2
        return ce_loss, ce_s1, ce_s2

    def forward(self, x):
        return self.proj_s1(x)

    def cond_forward(self, x2):
        return self.proj_s2(x2)


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, learn_pe):
        super(TemporalEmbedding, self).__init__()

        minute_size = 60
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if not learn_pe else nn.Embedding
        self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()

        minute_x = self.minute_embed(x[:, :, 0])
        hour_x = self.hour_embed(x[:, :, 1])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 3])
        month_x = self.month_embed(x[:, :, 4])

        return hour_x + weekday_x + day_x + month_x + minute_x
