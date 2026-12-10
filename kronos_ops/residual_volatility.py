"""Experimental continuous encoder and bounded log-variance residual head.

Research-only: inputs are historical features already available at an origin.
The caller owns chronological splits, feature scaling and a past-fitted baseline.
No checkpoint, data provider, or existing forecasting API is changed.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class ResidualVolatilityModel(nn.Module):
    """Direct multi-horizon variance forecasts, initialized at the baseline.

    Features are [batch, history, channels], with a boolean observed mask of the
    same shape. Baseline variances are [batch, horizons], in the same units as
    the targets. Each patch includes both observed values and missingness.
    All patches are historical: bidirectional attention within them is valid.
    """

    def __init__(self, channels, history, horizons, *, patch=8, width=64,
                 heads=4, layers=2, max_log_ratio=2.0):
        super().__init__()
        sizes = (channels, history, horizons, patch, width, heads, layers)
        if any(type(v) is not int or v < 1 for v in sizes):
            raise ValueError("dimensions must be positive integers")
        if history % patch or width % heads:
            raise ValueError("history must divide into patches and width into heads")
        if not math.isfinite(max_log_ratio) or not 0 < max_log_ratio <= 8:
            raise ValueError("max_log_ratio must be in (0, 8]")
        self.channels, self.history, self.horizons = channels, history, horizons
        self.patch = patch
        self.max_log_ratio = float(max_log_ratio)
        self.projection = nn.Linear(2 * channels * patch, width)
        self.position = nn.Parameter(torch.zeros(1, history // patch, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0,
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.head = nn.Linear(width, horizons)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, observed, baseline):
        if (features.ndim != 3 or features.shape[1:] != (self.history, self.channels)
                or features.shape[0] == 0 or not features.is_floating_point()):
            raise ValueError("features must be floating [batch, history, channels]")
        if observed.shape != features.shape or observed.dtype != torch.bool:
            raise ValueError("observed must be a boolean mask matching features")
        if (baseline.shape != (features.shape[0], self.horizons)
                or not baseline.is_floating_point()):
            raise ValueError("baseline must be floating [batch, horizons]")
        if features.device != observed.device or features.device != baseline.device:
            raise ValueError("features, observed and baseline must share a device")
        if not bool(observed.flatten(1).any(dim=1).all()):
            raise ValueError("each history must contain at least one observation")
        clean = torch.where(observed, features, 0.0)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("observed features must be finite")
        if not bool((torch.isfinite(baseline) & (baseline > 0)).all()):
            raise ValueError("baseline variance must be finite and positive")
        x = torch.cat((clean, observed.to(features.dtype)), dim=-1)
        x = self.projection(x.reshape(features.shape[0], self.history // self.patch, -1))
        x = x + self.position
        for block in self.blocks:
            x = block(x)
        # Keep the risk head and variance arithmetic in at least FP32 even when
        # the encoder is evaluated under BF16 autocast.
        raw = self.head(x.mean(dim=1))
        dtype = torch.float64 if baseline.dtype == torch.float64 else torch.float32
        correction = self.max_log_ratio * torch.tanh(raw.to(dtype))
        result = baseline.to(dtype) * torch.exp(correction)
        if not bool((torch.isfinite(result) & (result > 0)).all()):
            raise ValueError("variance forecast overflowed or underflowed")
        return result


def qlike_loss(actual, forecast):
    """Mean QLIKE for strictly positive realized/predicted variances.

    This normalized form has the same rankings as log(forecast) +
    actual/forecast, but is zero at a perfect forecast. Zero realized targets
    require an explicitly documented policy upstream, not an implicit epsilon.
    """
    if (actual.shape != forecast.shape or actual.numel() == 0
            or actual.device != forecast.device or not actual.is_floating_point()
            or not forecast.is_floating_point()):
        raise ValueError("actual and forecast must be matching nonempty floating tensors")
    dtype = torch.float64 if torch.float64 in (actual.dtype, forecast.dtype) else torch.float32
    a, f = actual.to(dtype), forecast.to(dtype)
    if not bool((torch.isfinite(a) & torch.isfinite(f) & (a > 0) & (f > 0)).all()):
        raise ValueError("QLIKE requires positive finite variance")
    delta = a.log() - f.log()
    loss = (torch.expm1(delta) - delta).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError("QLIKE overflowed")
    return loss
