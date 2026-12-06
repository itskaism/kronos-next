"""Tests for deterministic walk-forward validation splits."""

from __future__ import annotations

import math

import pandas as pd
import pytest


def _hourly_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")


def test_generate_walk_forward_splits_rolling_basic():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(20)
    splits = generate_walk_forward_splits(
        index,
        train_size=8,
        val_size=4,
        step_size=4,
        mode="rolling",
        embargo=0,
    )
    assert len(splits) == 3
    first = splits[0]
    assert first["fold"] == 0
    assert first["train_start_index"] == 0
    assert first["train_end_index"] == 7
    assert first["val_start_index"] == 8
    assert first["val_end_index"] == 11
    second = splits[1]
    assert second["fold"] == 1
    assert second["train_start_index"] == 4
    assert second["train_end_index"] == 11
    assert second["val_start_index"] == 12
    assert second["val_end_index"] == 15
    assert all(len(s["split_hash"]) == 64 for s in splits)


def test_generate_walk_forward_splits_expanding():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(24)
    splits = generate_walk_forward_splits(
        index,
        train_size=8,
        val_size=4,
        step_size=4,
        mode="expanding",
        embargo=0,
    )
    assert splits[0]["train_start_index"] == 0
    assert splits[0]["train_end_index"] == 7
    assert splits[1]["train_start_index"] == 0
    assert splits[1]["train_end_index"] == 11
    assert splits[2]["train_start_index"] == 0
    assert splits[2]["train_end_index"] == 15


def test_generate_walk_forward_splits_embargo_inserts_gap():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(20)
    splits = generate_walk_forward_splits(
        index,
        train_size=8,
        val_size=4,
        step_size=4,
        mode="rolling",
        embargo=2,
    )
    first = splits[0]
    assert first["train_end_index"] == 7
    assert first["val_start_index"] == 10  # embargo of 2 rows
    assert first["val_end_index"] == 13
    for split in splits:
        assert split["val_start_index"] - split["train_end_index"] - 1 >= 2


def test_generate_walk_forward_splits_step_defaults_to_val_size():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(20)
    splits = generate_walk_forward_splits(
        index, train_size=8, val_size=4, mode="rolling"
    )
    assert splits[0]["val_start_index"] == 8
    assert splits[1]["val_start_index"] == 12


def test_walk_forward_rejects_unsorted_index():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    bad = pd.DatetimeIndex(["2025-01-01", "2025-01-03", "2025-01-02"], tz="UTC")
    with pytest.raises(ValueError, match="strictly increasing"):
        generate_walk_forward_splits(bad, train_size=2, val_size=1)


def test_walk_forward_rejects_duplicates():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    bad = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-02"], tz="UTC")
    with pytest.raises(ValueError, match="duplicate"):
        generate_walk_forward_splits(bad, train_size=2, val_size=1)


def test_walk_forward_rejects_non_positive_windows():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(10)
    with pytest.raises(ValueError):
        generate_walk_forward_splits(index, train_size=0, val_size=1)
    with pytest.raises(ValueError):
        generate_walk_forward_splits(index, train_size=2, val_size=0)
    with pytest.raises(ValueError):
        generate_walk_forward_splits(index, train_size=2, val_size=1, step_size=0)
    with pytest.raises(ValueError):
        generate_walk_forward_splits(index, train_size=2, val_size=1, embargo=-1)


def test_walk_forward_rejects_invalid_mode():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(10)
    with pytest.raises(ValueError, match="mode"):
        generate_walk_forward_splits(
            index, train_size=4, val_size=2, mode="quantum"
        )


def test_walk_forward_rejects_insufficient_rows():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(5)
    with pytest.raises(ValueError, match="insufficient"):
        generate_walk_forward_splits(index, train_size=8, val_size=4)


def test_walk_forward_no_train_val_overlap():
    from kronos_ops.walk_forward import generate_walk_forward_splits

    index = _hourly_index(40)
    splits = generate_walk_forward_splits(
        index, train_size=10, val_size=4, step_size=4, mode="expanding", embargo=1
    )
    for split in splits:
        assert split["train_end_index"] < split["val_start_index"]
        assert split["val_start_index"] - split["train_end_index"] - 1 >= 1


def test_walk_forward_manifest_hash_is_stable():
    from kronos_ops.walk_forward import build_walk_forward_manifest

    index = _hourly_index(24)
    manifest_a = build_walk_forward_manifest(
        index,
        train_size=8,
        val_size=4,
        step_size=4,
        mode="rolling",
        embargo=0,
    )
    manifest_b = build_walk_forward_manifest(
        index,
        train_size=8,
        val_size=4,
        step_size=4,
        mode="rolling",
        embargo=0,
    )
    assert manifest_a["manifest_hash"] == manifest_b["manifest_hash"]
    assert manifest_a["schema_version"] == 1
    assert manifest_a["mode"] == "rolling"
    assert manifest_a["fold_count"] == len(manifest_a["splits"])
    assert manifest_a["splits"][0]["train_start"] == "2025-01-01T00:00:00+00:00"


def test_walk_forward_validation_report_passes_thresholds():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(24)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": split["fold"], "sharpe": 1.5, "mae": 0.05}
        for split in manifest["splits"]
    ]
    report = evaluate_walk_forward(
        manifest=manifest,
        fold_metrics=fold_metrics,
        thresholds={"sharpe": {"min": 1.0}, "mae": {"max": 0.1}},
    )
    assert report["ok"] is True
    assert report["reasons"] == []
    assert len(report["report_hash"]) == 64
    assert report["fold_count"] == manifest["fold_count"]
    assert report["per_fold"][0]["ok"] is True


def test_walk_forward_validation_report_fails_threshold():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    assert manifest["fold_count"] == 3
    fold_metrics = [
        {"fold": 0, "sharpe": 0.2, "mae": 0.05},
        {"fold": 1, "sharpe": 1.5, "mae": 0.5},
        {"fold": 2, "sharpe": 1.5, "mae": 0.05},
    ]
    report = evaluate_walk_forward(
        manifest=manifest,
        fold_metrics=fold_metrics,
        thresholds={"sharpe": {"min": 1.0}, "mae": {"max": 0.1}},
    )
    assert report["ok"] is False
    assert any("sharpe" in r for r in report["reasons"])
    assert any("mae" in r for r in report["reasons"])
    failing = [f for f in report["per_fold"] if not f["ok"]]
    assert len(failing) == 2


def test_walk_forward_validation_report_requires_all_folds():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(24)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [{"fold": 0, "sharpe": 1.5}]
    report = evaluate_walk_forward(
        manifest=manifest,
        fold_metrics=fold_metrics,
        thresholds={"sharpe": {"min": 1.0}},
    )
    assert report["ok"] is False
    assert any("missing" in reason.lower() for reason in report["reasons"])


def test_walk_forward_validation_rejects_non_finite_metric():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(24)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": 0, "sharpe": float("nan")},
        {"fold": 1, "sharpe": 1.5},
        {"fold": 2, "sharpe": 1.5},
    ]
    report = evaluate_walk_forward(
        manifest=manifest,
        fold_metrics=fold_metrics,
        thresholds={"sharpe": {"min": 1.0}},
    )
    assert report["ok"] is False
    assert any("finite" in reason.lower() for reason in report["reasons"])


def test_walk_forward_validation_rejects_unexpected_fold():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    assert manifest["fold_count"] == 3
    fold_metrics = [
        {"fold": 0, "sharpe": 1.5},
        {"fold": 1, "sharpe": 1.5},
        {"fold": 2, "sharpe": 1.5},
        {"fold": 99, "sharpe": 1.5},  # not in manifest
    ]
    report = evaluate_walk_forward(
        manifest=manifest,
        fold_metrics=fold_metrics,
        thresholds={"sharpe": {"min": 1.0}},
    )
    assert report["ok"] is False
    assert any("unexpected" in reason.lower() and "99" in reason for reason in report["reasons"])


def test_walk_forward_validation_rejects_empty_thresholds():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": split["fold"], "sharpe": 1.5} for split in manifest["splits"]
    ]
    with pytest.raises(ValueError, match="thresholds"):
        evaluate_walk_forward(
            manifest=manifest,
            fold_metrics=fold_metrics,
            thresholds={},
        )


def test_walk_forward_validation_rejects_non_mapping_thresholds():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": split["fold"], "sharpe": 1.5} for split in manifest["splits"]
    ]
    with pytest.raises(ValueError, match="thresholds"):
        evaluate_walk_forward(
            manifest=manifest,
            fold_metrics=fold_metrics,
            thresholds=[("sharpe", {"min": 1.0})],  # type: ignore[arg-type]
        )


def test_walk_forward_validation_rejects_non_mapping_threshold_bounds():
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": split["fold"], "sharpe": 1.5} for split in manifest["splits"]
    ]
    with pytest.raises(ValueError, match="bounds"):
        evaluate_walk_forward(
            manifest=manifest,
            fold_metrics=fold_metrics,
            thresholds={"sharpe": [1.0]},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize(
    "bad_bounds",
    [
        {"min": float("inf")},
        {"max": float("nan")},
        {"min": "1.0"},  # not numeric
        {},              # neither min nor max present
    ],
)
def test_walk_forward_validation_rejects_invalid_threshold_bound_values(bad_bounds):
    from kronos_ops.walk_forward import (
        build_walk_forward_manifest,
        evaluate_walk_forward,
    )

    index = _hourly_index(20)
    manifest = build_walk_forward_manifest(
        index, train_size=8, val_size=4, step_size=4, mode="rolling"
    )
    fold_metrics = [
        {"fold": split["fold"], "sharpe": 1.5} for split in manifest["splits"]
    ]
    with pytest.raises(ValueError):
        evaluate_walk_forward(
            manifest=manifest,
            fold_metrics=fold_metrics,
            thresholds={"sharpe": bad_bounds},
        )


@pytest.mark.parametrize("manifest", [{}, {"splits": [], "fold_count": 0}])
def test_walk_forward_evaluator_requires_at_least_one_fold(manifest):
    from kronos_ops.walk_forward import evaluate_walk_forward

    with pytest.raises(ValueError, match="fold_count"):
        evaluate_walk_forward(
            manifest=manifest, fold_metrics=[], thresholds={"sharpe": {"min": 1.0}}
        )

    report = evaluate_walk_forward(
        manifest={"splits": [{"fold": 0}]},
        fold_metrics=[{"fold": 0, "sharpe": 1.5}],
        thresholds={"sharpe": {"min": 1.0}},
    )
    assert report["ok"] is True
    assert report["fold_count"] == 1
