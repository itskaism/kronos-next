"""Experimental shared multi-context encoder and direct marginal task heads."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MAX_CONTEXT_VALUES = 4_000_000
MAX_ATTENTION_CELLS = 8_000_000


def stack_aligned_contexts(contexts):
    """Stack ordered as-of contexts with identical decisions and feature shapes.

    The first stream is the primary instrument/timeframe. Inputs must be built
    from observed versions on declared grids (see asof_context). This helper
    checks identity of decision clocks, not instrument provenance or causality
    of feature engineering. A missing stream remains masked.
    """
    if not isinstance(contexts, (list, tuple)) or not 1 <= len(contexts) <= 16:
        raise ValueError("require 1..16 ordered contexts")
    values, masks = [], []
    for row in contexts:
        if not isinstance(row, dict) or set(row) != {"values", "observed", "close_at", "origin"}:
            raise ValueError("invalid aligned context record")
        x, m, t, origin = (np.asarray(row[key]) for key in ("values", "observed", "close_at", "origin"))
        if (x.ndim != 3 or x.dtype.kind != "f" or not all(x.shape)
                or m.shape != x.shape or m.dtype.kind != "b"
                or t.shape != x.shape[:2] or t.dtype.kind != "i"
                or origin.shape != (len(x),) or origin.dtype.kind != "i"
                or (origin[1:] <= origin[:-1]).any() or (t[:, 1:] <= t[:, :-1]).any()
                or (t > origin[:, None]).any() or not np.isfinite(x[m]).all()):
            raise ValueError("invalid values, masks or historical clocks")
        if values and (x.shape != values[0].shape or not np.array_equal(origin, reference)):
            raise ValueError("context decisions or feature shapes do not match")
        if x.size * len(contexts) > MAX_CONTEXT_VALUES:
            raise ValueError("context stack exceeds the pilot budget")
        reference = origin
        values.append(np.where(m, x, 0.0))
        masks.append(m)
    if not masks[0].any(axis=(1, 2)).all():
        raise ValueError("primary context is required at every decision")
    return {"values": np.stack(values, axis=1), "observed": np.stack(masks, axis=1),
            "origin": reference.copy()}


class MultiContextForecaster(nn.Module):
    """Ablation-sized multi-stream model, not a checkpoint-compatible Kronos.

    Streams have the same declared channel semantics and history length, but
    may represent different timeframes/instruments. Optional numeric context
    (e.g. already delivered economic factors) uses a separate masked token.
    Marginal task heads do not imply a joint scenario distribution.
    """

    def __init__(self, streams, history, channels, horizons, *, patch=4, width=32,
                 heads=4, layers=1, domains=0, adapter_rank=4, aux_channels=0,
                 fusion="attention", quantiles=(.1, .5, .9), max_log_ratio=2.):
        super().__init__()
        dims = (streams, history, channels, horizons, patch, width, heads, layers, adapter_rank)
        if any(type(v) is not int or v < 1 for v in dims) or streams > 16:
            raise ValueError("dimensions must be positive integers; at most 16 streams")
        if history > 4096 or channels > 64 or horizons > 128 or width > 512 or heads > 16 or layers > 8:
            raise ValueError("model exceeds the pilot dimension budget")
        if history % patch or width % heads or adapter_rank > width:
            raise ValueError("incompatible patch, head or adapter dimensions")
        if type(domains) is not int or not 0 <= domains <= 32 or type(aux_channels) is not int or not 0 <= aux_channels <= 256:
            raise ValueError("invalid domain or auxiliary dimensions")
        if fusion not in ("primary", "concat", "mean", "attention"):
            raise ValueError("fusion must be primary, concat, mean or attention")
        if (not isinstance(quantiles, tuple) or not 2 <= len(quantiles) <= 32
                or any(isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 < q < 1 for q in quantiles)
                or tuple(sorted(set(quantiles))) != quantiles):
            raise ValueError("quantiles must be strictly increasing levels in (0,1)")
        if isinstance(max_log_ratio, bool) or not math.isfinite(max_log_ratio) or not 0 < max_log_ratio <= 8:
            raise ValueError("max_log_ratio must be in (0,8]")
        self.streams, self.history, self.channels, self.horizons = streams, history, channels, horizons
        self.patch, self.width, self.domains, self.aux_channels = patch, width, domains, aux_channels
        self.fusion, self.quantiles, self.max_log_ratio = fusion, quantiles, float(max_log_ratio)
        self.heads = heads
        self.projection = nn.Linear(2 * patch * channels, width)
        self.position = nn.Parameter(torch.empty(1, history // patch, width))
        self.stream_id = nn.Parameter(torch.empty(1, streams + int(aux_channels > 0), width))
        nn.init.normal_(self.position, std=.02)
        nn.init.normal_(self.stream_id, std=.02)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.,
                                                                 batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        self.aux = nn.Linear(2 * aux_channels, width) if aux_channels else None
        self.cross = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True) if fusion == "attention" else None
        self.concat = nn.Linear((streams + int(aux_channels > 0)) * width, width) if fusion == "concat" else None
        self.norm = nn.LayerNorm(width)
        if domains:
            self.down = nn.Parameter(torch.empty(domains, width, adapter_rank))
            self.up = nn.Parameter(torch.zeros(domains, adapter_rank, width))
            nn.init.normal_(self.down, std=width ** -.5)
        self.returns = nn.Linear(width, horizons * len(quantiles))
        self.variance = nn.Linear(width, horizons)
        self.event = nn.Linear(width, horizons)
        nn.init.zeros_(self.variance.weight)
        nn.init.zeros_(self.variance.bias)

    @staticmethod
    def _masked(x, observed):
        if observed.shape != x.shape or observed.dtype != torch.bool or not x.is_floating_point() or x.device != observed.device:
            raise ValueError("floating values require matching boolean masks on the same device")
        clean = torch.where(observed, x, 0.)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("observed values must be finite")
        return torch.cat((clean, observed.to(x.dtype)), dim=-1)

    def encode(self, values, observed, domain_ids, *, auxiliary=None, auxiliary_observed=None):
        if values.ndim != 4 or values.shape[1:] != (self.streams, self.history, self.channels) or not len(values):
            raise ValueError("values must be [batch,streams,history,channels]")
        b = len(values)
        if (values.numel() > MAX_CONTEXT_VALUES
                or b * self.streams * self.heads * (self.history // self.patch) ** 2 > MAX_ATTENTION_CELLS):
            raise ValueError("batch exceeds the pilot context or attention budget")
        if values.dtype != self.projection.weight.dtype:
            raise ValueError("values must match model parameter dtype; use autocast for mixed precision")
        if (domain_ids.shape != (b,) or domain_ids.dtype != torch.long or domain_ids.device != values.device
                or not bool(((domain_ids >= -1) & (domain_ids < self.domains)).all())):
            raise ValueError("domain IDs must be registered or -1 for shared-only")
        x = self._masked(values, observed)
        present = observed.flatten(2).any(dim=-1)
        if not bool(present[:, 0].all()):
            raise ValueError("primary stream must be observed")
        x = self.projection(x.reshape(b * self.streams, self.history // self.patch, -1)) + self.position
        for block in self.blocks:
            x = block(x)
        tokens = x.mean(dim=1).reshape(b, self.streams, self.width)
        if self.aux_channels:
            if (auxiliary is None or auxiliary_observed is None or auxiliary.shape != (b, self.aux_channels)
                    or auxiliary.device != values.device or auxiliary.dtype != values.dtype):
                raise ValueError("auxiliary features and mask are required by this configuration")
            tokens = torch.cat((tokens, self.aux(self._masked(auxiliary, auxiliary_observed))[:, None]), dim=1)
            present = torch.cat((present, auxiliary_observed.any(dim=1, keepdim=True)), dim=1)
        elif auxiliary is not None or auxiliary_observed is not None:
            raise ValueError("unexpected auxiliary context")
        tokens = tokens + self.stream_id
        tokens = torch.where(present[:, :, None], tokens, 0.)
        primary = tokens[:, 0]
        if self.fusion == "attention":
            fused, _ = self.cross(primary[:, None], tokens, tokens, key_padding_mask=~present, need_weights=False)
            fused = primary + fused[:, 0]
        elif self.fusion == "concat":
            fused = self.concat(tokens.reshape(b, -1))
        elif self.fusion == "mean":
            fused = tokens.sum(dim=1) / present.sum(dim=1, keepdim=True)
        else:
            fused = primary
        fused = self.norm(fused)
        if self.domains:
            ix = domain_ids.clamp_min(0)
            hidden = F.gelu(torch.bmm(fused[:, None], self.down[ix]))
            delta = torch.bmm(hidden, self.up[ix])[:, 0]
            fused = fused + torch.where(domain_ids[:, None] >= 0, delta, 0.)
        return fused

    def _return_quantiles(self, z):
        # Keep direct distribution arithmetic at least FP32 under autocast.
        raw = self.returns(z)
        raw = raw.to(torch.float64 if raw.dtype == torch.float64 else torch.float32)
        raw = raw.reshape(len(z), self.horizons, len(self.quantiles))
        quantiles = torch.cat((raw[..., :1], raw[..., :1] + F.softplus(raw[..., 1:]).cumsum(dim=-1)), dim=-1)
        if not bool(torch.isfinite(quantiles).all()):
            raise ValueError("nonfinite return quantiles")
        return quantiles

    def forecast_returns(self, values, observed, domain_ids, *, auxiliary=None, auxiliary_observed=None):
        """Train or score only the return task; no dummy variance baseline."""
        z = self.encode(values, observed, domain_ids, auxiliary=auxiliary, auxiliary_observed=auxiliary_observed)
        return self._return_quantiles(z)

    def forward(self, values, observed, domain_ids, baseline, *, auxiliary=None, auxiliary_observed=None):
        if (baseline.shape != (len(values), self.horizons) or not baseline.is_floating_point()
                or baseline.device != values.device or not bool((torch.isfinite(baseline) & (baseline > 0)).all())):
            raise ValueError("baseline must be positive finite [batch,horizons]")
        z = self.encode(values, observed, domain_ids, auxiliary=auxiliary, auxiliary_observed=auxiliary_observed)
        quantiles = self._return_quantiles(z)
        dtype = torch.float64 if baseline.dtype == torch.float64 else torch.float32
        variance = baseline.to(dtype) * torch.exp(self.max_log_ratio * torch.tanh(self.variance(z).to(dtype)))
        logits = self.event(z)
        probability = torch.sigmoid(logits.to(torch.float64 if logits.dtype == torch.float64 else torch.float32))
        if not bool(torch.isfinite(quantiles).all() & torch.isfinite(probability).all()
                    & (torch.isfinite(variance) & (variance > 0)).all()):
            raise ValueError("nonfinite task output")
        return {"return_quantiles": quantiles, "variance": variance, "event_probability": probability}


def pinball_loss(actual, forecast, levels):
    """Mean quantile loss; actual and forecast are in the same return units."""
    if (not actual.is_floating_point() or not forecast.is_floating_point() or actual.device != forecast.device
            or actual.ndim != 2 or not actual.numel() or forecast.shape != (*actual.shape, len(levels))):
        raise ValueError("require aligned [batch,horizon] targets and quantile forecasts")
    dtype = torch.float64 if torch.float64 in (actual.dtype, forecast.dtype) else torch.float32
    q = torch.as_tensor(levels, dtype=dtype, device=actual.device)
    f = forecast.to(dtype)
    if (q.ndim != 1 or len(q) < 2 or not bool(((q > 0) & (q < 1)).all())
            or not bool((q[1:] > q[:-1]).all()) or not bool(torch.isfinite(actual).all() & torch.isfinite(f).all())
            or not bool((f[..., 1:] >= f[..., :-1]).all())):
        raise ValueError("invalid quantile levels, targets or crossing forecasts")
    error = actual.to(dtype)[..., None] - f
    loss = torch.maximum(q * error, (q - 1) * error).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite pinball loss")
    return loss
