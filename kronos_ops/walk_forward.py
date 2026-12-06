"""Deterministic chronological walk-forward split planning.

Generates train/validation index folds for ordered time-series data with
optional rolling or expanding train windows, fixed validation windows,
configurable step size, and an optional embargo gap that prevents
look-through between train and validation. The split planner is pure
control-plane: it only validates and slices indices, it does not run a
model. Reports are fail-closed and stably hashable.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import pandas as pd

from .config_hash import hash_mapping


SCHEMA_VERSION = 1
_VALID_MODES: frozenset[str] = frozenset({"rolling", "expanding"})


def _coerce_index(index: pd.DatetimeIndex | pd.Index) -> pd.DatetimeIndex:
    from .data_contract import parse_research_timestamps

    coerced = parse_research_timestamps(index)
    if coerced.hasnans:
        raise ValueError("walk-forward index must not contain NaT")
    if not coerced.is_unique:
        raise ValueError("walk-forward index must not contain duplicate timestamps")
    if not coerced.is_monotonic_increasing or any(
        coerced[i] >= coerced[i + 1] for i in range(len(coerced) - 1)
    ):
        raise ValueError("walk-forward index must be strictly increasing")
    return coerced


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _iso(ts: pd.Timestamp) -> str:
    import pandas as pd

    return pd.Timestamp(ts).isoformat()


def _split_payload(
    *,
    fold: int,
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    timestamps: pd.DatetimeIndex,
) -> dict:
    payload = {
        "fold": fold,
        "train_start_index": train_start,
        "train_end_index": train_end,
        "val_start_index": val_start,
        "val_end_index": val_end,
        "train_start": _iso(timestamps[train_start]),
        "train_end": _iso(timestamps[train_end]),
        "val_start": _iso(timestamps[val_start]),
        "val_end": _iso(timestamps[val_end]),
        "train_size": train_end - train_start + 1,
        "val_size": val_end - val_start + 1,
        "timestamp_timezone": str(timestamps.tz) if timestamps.tz is not None else "floating_unknown",
    }
    payload["split_hash"] = hash_mapping(payload)
    return payload


def generate_walk_forward_splits(
    index: pd.DatetimeIndex | pd.Index,
    *,
    train_size: int,
    val_size: int,
    step_size: int | None = None,
    mode: str = "rolling",
    embargo: int = 0,
    label_ends: Sequence[Any] | None = None,
) -> list[dict]:
    """Return chronological train/validation folds for ``index``.

    Modes:
      - ``rolling``: fixed-length train window slides forward by ``step_size``.
      - ``expanding``: train window grows to include all rows up to the
        embargo boundary; validation still slides by ``step_size``.

    The embargo inserts a gap of ``embargo`` rows between the last train
    row and the first validation row to prevent look-through bleed. Folds
    are emitted in order; the first val window is always immediately after
    the initial train block (plus embargo).

    With ``label_ends``, use ``frame.iloc[fold["train_indices"]]`` to consume a
    training fold. Purging can leave interior holes: start/end bounds are only
    an enclosing range, and slicing that range can reintroduce leaked labels.
    ``train_size`` is the number of retained indices, not the enclosing span.
    """
    timestamps = _coerce_index(index)
    from .data_contract import parse_research_timestamps, require_same_clock

    labels = None
    if label_ends is not None:
        labels = parse_research_timestamps(label_ends)
        require_same_clock(timestamps, labels)
        if len(labels) != len(timestamps) or labels.hasnans:
            raise ValueError("label_ends must align exactly with the origin index")
        if (labels < timestamps).any():
            raise ValueError("label ends must be at or after origins")
    train_size = _check_positive_int("train_size", train_size)
    val_size = _check_positive_int("val_size", val_size)
    embargo = _check_non_negative_int("embargo", embargo)
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}")
    if step_size is None:
        step_size = val_size
    step_size = _check_positive_int("step_size", step_size)

    n = len(timestamps)
    minimum = train_size + embargo + val_size
    if n < minimum:
        raise ValueError(
            f"insufficient rows: need at least {minimum}, got {n}"
        )

    splits: list[dict] = []
    fold = 0
    val_start = train_size + embargo
    while val_start + val_size - 1 < n:
        if mode == "rolling":
            train_start = val_start - embargo - train_size
        else:  # expanding
            train_start = 0
        train_end = val_start - embargo - 1
        val_end = val_start + val_size - 1
        splits.append(
            _split_payload(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                timestamps=timestamps,
            )
        )
        if labels is not None:
            eligible = [i for i in range(train_start, train_end + 1) if labels[i] < timestamps[val_start]]
            if not eligible:
                raise ValueError("label-end purge leaves an empty training fold")
            split = splits[-1]
            split["train_indices"] = eligible
            split["purged_label_overlap"] = train_end - train_start + 1 - len(eligible)
            split["train_start_index"] = eligible[0]
            split["train_start"] = _iso(timestamps[eligible[0]])
            split["train_end_index"] = eligible[-1]
            split["train_end"] = _iso(timestamps[eligible[-1]])
            split["train_size"] = len(eligible)
            split["label_end_hash"] = hash_mapping({"label_ends": [_iso(ts) for ts in labels[train_start:val_end + 1]]})
            split["split_hash"] = hash_mapping({key: value for key, value in split.items() if key != "split_hash"})
        fold += 1
        val_start += step_size

    if not splits:
        raise ValueError("walk-forward produced no folds")
    return splits


def build_walk_forward_manifest(
    index: pd.DatetimeIndex | pd.Index,
    *,
    train_size: int,
    val_size: int,
    step_size: int | None = None,
    mode: str = "rolling",
    embargo: int = 0,
    label_ends: Sequence[Any] | None = None,
) -> dict:
    """Return a deterministic, hashable manifest describing a fold plan."""
    splits = generate_walk_forward_splits(
        index,
        train_size=train_size,
        val_size=val_size,
        step_size=step_size,
        mode=mode,
        embargo=embargo,
        label_ends=label_ends,
    )
    manifest: dict = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "train_size": int(train_size),
        "val_size": int(val_size),
        "step_size": int(step_size if step_size is not None else val_size),
        "embargo": int(embargo),
        "fold_count": len(splits),
        "timestamp_timezone": splits[0]["timestamp_timezone"],
        "label_end_policy": "purge_at_validation_start" if label_ends is not None else "not_supplied",
        "splits": splits,
    }
    manifest["manifest_hash"] = hash_mapping(manifest)
    return manifest


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_thresholds(thresholds: Any) -> None:
    if not isinstance(thresholds, Mapping):
        raise ValueError("thresholds must be a non-empty mapping")
    if not thresholds:
        raise ValueError("thresholds must be a non-empty mapping")
    for metric_name, bounds in thresholds.items():
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError("threshold metric names must be non-empty strings")
        if not isinstance(bounds, Mapping):
            raise ValueError(
                f"threshold bounds for {metric_name!r} must be a mapping"
            )
        if not bounds:
            raise ValueError(
                f"threshold bounds for {metric_name!r} must include min or max"
            )
        unknown = set(bounds) - {"min", "max"}
        if unknown:
            raise ValueError(
                f"threshold bounds for {metric_name!r} have unknown keys: {sorted(unknown)}"
            )
        if "min" not in bounds and "max" not in bounds:
            raise ValueError(
                f"threshold bounds for {metric_name!r} must include min or max"
            )
        for key in ("min", "max"):
            if key in bounds and not _is_finite_number(bounds[key]):
                raise ValueError(
                    f"threshold bound {metric_name}.{key} must be a finite number"
                )


def evaluate_walk_forward(
    *,
    manifest: Mapping[str, Any],
    fold_metrics: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, Mapping[str, float]],
) -> dict:
    """Compare per-fold metrics against thresholds and emit a report.

    ``thresholds`` maps a metric name to an inclusive bound dict, e.g.
    ``{"sharpe": {"min": 1.0}, "mae": {"max": 0.1}}``. The report is
    fail-closed: an empty fold set raises ValueError; missing fold metrics,
    non-finite metrics, or any threshold violation marks ``ok=False``.
    """
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a mapping")
    _validate_thresholds(thresholds)
    expected_folds = {split["fold"] for split in manifest.get("splits", [])}
    _check_positive_int("walk_forward fold_count", len(expected_folds))
    seen_folds: dict[int, Mapping[str, Any]] = {}
    reasons: list[str] = []

    for entry in fold_metrics:
        if not isinstance(entry, Mapping) or "fold" not in entry:
            raise ValueError("fold_metrics entries must be mappings with 'fold'")
        fold_id = entry["fold"]
        if fold_id in seen_folds:
            raise ValueError(f"duplicate fold metric for fold={fold_id}")
        seen_folds[fold_id] = entry

    missing = sorted(expected_folds - set(seen_folds))
    if missing:
        reasons.append(f"missing fold metrics for folds: {missing}")
    unexpected = sorted(set(seen_folds) - expected_folds)
    if unexpected:
        reasons.append(f"unexpected fold metrics for folds: {unexpected}")

    per_fold: list[dict] = []
    for fold_id in sorted(expected_folds):
        entry = seen_folds.get(fold_id)
        fold_reasons: list[str] = []
        metric_values: dict[str, float] = {}
        if entry is None:
            fold_reasons.append("fold metrics missing")
        else:
            for metric_name, bounds in thresholds.items():
                value = entry.get(metric_name)
                if value is None:
                    fold_reasons.append(f"{metric_name} missing")
                    continue
                if not _is_finite_number(value):
                    fold_reasons.append(f"{metric_name} must be a finite number")
                    continue
                metric_values[metric_name] = float(value)
                lower = bounds.get("min")
                upper = bounds.get("max")
                if lower is not None and float(value) < float(lower):
                    fold_reasons.append(
                        f"{metric_name}={value} below min={lower}"
                    )
                if upper is not None and float(value) > float(upper):
                    fold_reasons.append(
                        f"{metric_name}={value} above max={upper}"
                    )
        per_fold.append(
            {
                "fold": fold_id,
                "ok": not fold_reasons,
                "metrics": metric_values,
                "reasons": fold_reasons,
            }
        )
        for reason in fold_reasons:
            reasons.append(f"fold {fold_id}: {reason}")

    report = {
        "schema_version": SCHEMA_VERSION,
        "ok": not reasons,
        "reasons": reasons,
        "fold_count": len(expected_folds),
        "manifest_hash": manifest.get("manifest_hash"),
        "thresholds": {
            name: dict(bounds) for name, bounds in thresholds.items()
        },
        "per_fold": per_fold,
    }
    report["report_hash"] = hash_mapping(report)
    return report


def validate_walk_forward_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Re-evaluate stored fold values and thresholds, not claimed verdicts."""
    if not isinstance(report, Mapping):
        raise ValueError("walk_forward report must be a mapping")
    count = report.get("fold_count")
    _check_positive_int("walk_forward fold_count", count)
    manifest_hash = report.get("manifest_hash")
    if (
        not isinstance(manifest_hash, str)
        or len(manifest_hash) != 64
        or any(c not in "0123456789abcdef" for c in manifest_hash)
    ):
        raise ValueError("walk_forward manifest_hash must be 64-char lowercase hex")
    per_fold = report.get("per_fold")
    if not isinstance(per_fold, list) or not per_fold:
        raise ValueError("walk_forward per_fold must be a non-empty list")
    if len(per_fold) != count:
        raise ValueError("walk_forward fold_count must equal len(per_fold)")
    metrics = []
    for entry in per_fold:
        if not isinstance(entry, Mapping):
            raise ValueError("walk_forward per_fold entries must be mappings")
        fold = _check_non_negative_int("walk_forward fold", entry.get("fold"))
        values = entry.get("metrics")
        if not isinstance(values, Mapping):
            raise ValueError("walk_forward per_fold metrics must be a mapping")
        if any(not _is_finite_number(value) for value in values.values()):
            raise ValueError("walk_forward metrics must be finite numbers")
        metrics.append({**values, "fold": fold})
    replayed = evaluate_walk_forward(
        manifest={
            "manifest_hash": manifest_hash,
            "splits": [{"fold": fold} for fold in range(count)],
        },
        fold_metrics=metrics,
        thresholds=report.get("thresholds"),
    )
    reasons = list(replayed["reasons"])
    for field in ("schema_version", "ok", "reasons", "per_fold"):
        if report.get(field) != replayed[field]:
            reasons.append(f"walk_forward {field} does not match metric replay")
    payload = {key: value for key, value in report.items() if key != "report_hash"}
    if report.get("report_hash") != hash_mapping(payload):
        reasons.append("walk_forward report_hash mismatch with recomputed hash")
    return {"ok": not reasons, "reasons": reasons}


__all__ = [
    "SCHEMA_VERSION",
    "build_walk_forward_manifest",
    "evaluate_walk_forward",
    "generate_walk_forward_splits",
    "validate_walk_forward_report",
]
