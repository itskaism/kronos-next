"""Plain facts about a set of sampled forecast paths, for the forecast's record.

Reports only: nothing here filters, repairs or changes a path.

``repair_report`` says how much of what the model sampled was not a valid candle before the repair.
The forecast contract repairs every path (high and low are moved to contain open and close, negative
volume and amount are set to zero); the receipt records how many numbers changed, not the share of
bars and paths nor the reason.  The fork Chen1303005809/Kronos (15544d7) reports 37.65% valid paths
out of 329,856 for a frozen Kronos-small on hourly commodity futures (their figure, not reproduced
here), so the share is worth showing next to every forecast.

``agreement_report`` says whether the sampled paths of one series agree with each other and how far
they go, and raises a flag when they are unanimous or far out.  On strongly trending inputs the
released model can return paths that all agree and leave the price by a wide margin (reported by the
forks tommykam/Kronos and miroslav-drska/Kronos at 68c2440, and in arXiv 2611.12141).  The limits
are judgement, stated and versioned below: the flag is for the reader and must never be used as a
filter.
"""
from __future__ import annotations

import numpy as np

REPAIR_REASONS = ("high_below_open_or_close", "low_above_open_or_close", "negative_volume", "negative_amount")

AGREEMENT_RULE_VERSION = 1
# Five paths that are each up or down with equal chance agree 6.25% of the time; four, 12.5%. With
# fewer than five the two agreement questions are not judged at all (reported as null).
MIN_PATHS_FOR_AGREEMENT = 5
# The median path ending further from the last close than this many standard deviations of the
# context's closes.
MEDIAN_MOVE_LIMIT_SD = 3.0


def _paths(raw_paths) -> np.ndarray:
    raw = np.asarray(raw_paths, dtype=np.float64)
    if raw.ndim != 4 or raw.shape[-1] != 6 or 0 in raw.shape:
        raise ValueError("raw_paths must have shape [B,N,H,6] with positive dimensions.")
    if not np.isfinite(raw).all():
        raise ValueError("raw_paths must be finite.")
    return raw


def repair_report(raw_paths) -> dict:
    """Share of sampled bars and paths that were not valid candles, by reason, over all series.

    Also how many bars and paths hold a price at or below zero. The repair leaves those alone when the candle
    is ordered; after a positive history such a path is not a forecast of that instrument, and the reader is told.
    """
    raw = _paths(raw_paths)
    open_, high, low, close, volume, amount = (raw[..., column] for column in range(6))
    reasons = dict(zip(REPAIR_REASONS, (
        high < np.maximum(open_, close), low > np.minimum(open_, close), volume < 0, amount < 0)))
    invalid = np.logical_or.reduce(list(reasons.values()))  # [B,N,H]: the bars the repair changes
    damaged_paths = invalid.any(axis=-1)
    not_positive = (raw[..., :4] <= 0).any(axis=-1)  # [B,N,H]: open, high, low or close at or below zero
    return {
        "paths": int(damaged_paths.size),
        "bars": int(invalid.size),
        "invalid_bars": int(invalid.sum()),
        "invalid_bar_share": float(invalid.mean()),
        "paths_with_an_invalid_bar": int(damaged_paths.sum()),
        "path_share_with_an_invalid_bar": float(damaged_paths.mean()),
        "invalid_bars_by_reason": {name: int(mask.sum()) for name, mask in reasons.items()},
        "bars_with_a_price_at_or_below_zero": int(not_positive.sum()),
        "paths_with_a_price_at_or_below_zero": int(not_positive.any(axis=-1).sum()),
    }


def agreement_report(series_paths, context_close) -> dict:
    """Whether the sampled paths [N,H,6] of one series agree, measured against its context closes.

    ``degenerate`` is true when a trigger fired: every path ends on the same side of the last context
    close; the last context close lies outside the span of the paths' first forecast bars (open to
    close); or the median path ends more than ``MEDIAN_MOVE_LIMIT_SD`` context standard deviations
    away.  The first two are judged only with at least ``MIN_PATHS_FOR_AGREEMENT`` paths.
    """
    raw = _paths(np.asarray(series_paths, dtype=np.float64)[None])[0]
    context = np.asarray(context_close, dtype=np.float64)
    if context.ndim != 1 or context.size == 0 or not np.isfinite(context).all():
        raise ValueError("context_close must be a finite, non-empty one-dimensional series.")
    last, spread = float(context[-1]), float(context.std())
    final = raw[:, -1, 3]
    share_up, share_down = float((final > last).mean()), float((final < last).mean())
    judged = raw.shape[0] >= MIN_PATHS_FOR_AGREEMENT
    same_side = bool(share_up == 1.0 or share_down == 1.0) if judged else None
    first_open, first_close = raw[:, 0, 0], raw[:, 0, 3]
    span_low = float(np.minimum(first_open, first_close).min())
    span_high = float(np.maximum(first_open, first_close).max())
    excluded = bool(last < span_low or last > span_high) if judged else None
    median_move_sd = float((np.median(final) - last) / spread) if spread > 0 else None
    triggers = [name for name, fired in (
        ("paths_same_side_at_horizon", same_side is True),
        ("first_bar_band_excludes_last_close", excluded is True),
        ("median_move_beyond_limit", median_move_sd is not None and abs(median_move_sd) > MEDIAN_MOVE_LIMIT_SD),
    ) if fired]
    return {
        "rule_version": AGREEMENT_RULE_VERSION,
        "paths": int(raw.shape[0]),
        "min_paths_for_agreement": MIN_PATHS_FOR_AGREEMENT,
        "share_of_paths_above_last_close_at_horizon": share_up,
        "share_of_paths_below_last_close_at_horizon": share_down,
        "paths_same_side_at_horizon": same_side,
        "first_bar_band_excludes_last_close": excluded,
        "median_move_in_window_sd": median_move_sd,
        "median_move_limit_sd": MEDIAN_MOVE_LIMIT_SD,
        "degenerate": bool(triggers),
        "triggers": triggers,
    }


def forecast_checks(result, context_closes=None) -> dict:
    """The reports of this module for one ``ForecastResult``, ready for a forecast's provenance.

    ``context_closes`` holds one series of context closes per forecast series, in order; without it
    only the repair report is made.
    """
    checks = {"repair": repair_report(result.raw_paths)}
    if context_closes is not None:
        if len(context_closes) != len(result.raw_paths):
            raise ValueError("context_closes must hold one series of closes per forecast series.")
        checks["agreement"] = [agreement_report(paths, closes)
                               for paths, closes in zip(result.raw_paths, context_closes)]
    return checks
