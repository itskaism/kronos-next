"""Parity tests comparing native Rust forecast checks and summaries with Python."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from kronos_ops.forecast_checks import (
    MEDIAN_MOVE_LIMIT_SD,
    MIN_PATHS_FOR_AGREEMENT,
    agreement_report,
    repair_report,
)
from kronos_ops.forecast_receipt import summarize_forecast
from model.forecast import ForecastResult
from model.kronos import enforce_ohlc_invariants

if os.environ.get("KRONOS_TEST_NATIVE_MODULE") == "1":
    import _kronos_native
else:
    _kronos_native = pytest.importorskip("_kronos_native")

VALID_BAR = np.array([10.0, 12.0, 9.0, 11.0, 5.0, 50.0], dtype=np.float64)
CONTEXT = np.array([98.0, 99.0, 101.0, 102.0, 100.0], dtype=np.float64)
LAST = 100.0
SPREAD = float(np.sqrt(2.0))


def _assert_json_parity(actual, expected, *, path="root"):
    assert type(actual) is type(expected), f"{path}: type {type(actual)} != {type(expected)}"
    if isinstance(expected, dict):
        assert set(actual.keys()) == set(expected.keys()), f"{path}: keys differ"
        for key in expected:
            _assert_json_parity(actual[key], expected[key], path=f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: len {len(actual)} != {len(expected)}"
        for idx, (a, e) in enumerate(zip(actual, expected)):
            _assert_json_parity(a, e, path=f"{path}[{idx}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12), f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _rust_repair(raw: np.ndarray) -> dict:
    b, n, h, _ = raw.shape
    return json.loads(_kronos_native.repair_report_json(raw.ravel().tolist(), (b, n, h)))


def _rust_agreement(series: np.ndarray, context_close) -> dict:
    n, h, _ = series.shape
    return json.loads(
        _kronos_native.agreement_report_json(series.ravel().tolist(), (n, h), list(context_close))
    )


def _rust_summary(raw: np.ndarray, repaired: np.ndarray) -> dict:
    b, n, h, _ = raw.shape
    return json.loads(
        _kronos_native.summarize_forecast_json(
            raw.ravel().tolist(), repaired.ravel().tolist(), (b, n, h)
        )
    )


def _make_agreement_series(first_opens, first_closes, finals, horizon=3) -> np.ndarray:
    count = len(finals)
    raw = np.zeros((count, horizon, 6), dtype=np.float64)
    raw[:, :, 0] = raw[:, :, 3] = LAST
    raw[:, 0, 0] = first_opens
    raw[:, 0, 3] = first_closes
    raw[:, -1, 3] = finals
    raw[:, :, 1] = np.maximum(raw[:, :, 0], raw[:, :, 3]) + 1.0
    raw[:, :, 2] = np.minimum(raw[:, :, 0], raw[:, :, 3]) - 1.0
    return raw


def _make_result(raw: np.ndarray) -> ForecastResult:
    repaired = enforce_ohlc_invariants(raw)
    batches, _, horizon, _ = raw.shape
    stamps = [pd.date_range("2026-01-01", periods=horizon, freq="h")] * batches
    return ForecastResult(raw_paths=raw, repaired_paths=repaired, timestamps=stamps, metadata={})


def test_repair_report_parity_valid_faults_and_nonpositive_prices():
    valid = np.tile(VALID_BAR, (2, 4, 3, 1))
    _assert_json_parity(_rust_repair(valid), repair_report(valid))

    # Each reason individually and combined on one bar.
    for col, value in [(1, 10.5), (2, 10.5), (4, -1.0), (5, -1.0)]:
        raw = np.tile(VALID_BAR, (1, 4, 3, 1))
        raw[0, 2, 1, col] = value
        _assert_json_parity(_rust_repair(raw), repair_report(raw))

    multi = np.tile(VALID_BAR, (2, 3, 4, 1))
    multi[0, 0, 0, :4] = [-1.0, -0.5, -2.0, -1.5]
    multi[0, 0, 2, 2] = 0.0
    multi[1, 2, 3, 0] = 0.0
    multi[1, 1, 1, 4] = 0.0
    multi[1, 0, 1, 1] = 10.5
    multi[1, 0, 1, 4] = -2.0
    _assert_json_parity(_rust_repair(multi), repair_report(multi))

    rng = np.random.default_rng(17)
    mixed = rng.normal(loc=[10.0, 10.4, 9.6, 10.0, 1.0, 1.0], scale=0.6, size=(3, 7, 11, 6))
    _assert_json_parity(_rust_repair(mixed), repair_report(mixed))


def test_agreement_report_parity_across_triggers_counts_and_spreads():
    quiet = [99.0, 101.0, 99.5, 100.5, 99.8, 100.2]
    straddle_o, straddle_c = [99.5] * 6, [100.5] * 6
    far = LAST + (MEDIAN_MOVE_LIMIT_SD + 1.5) * SPREAD

    cases = [
        (_make_agreement_series(straddle_o, straddle_c, quiet), CONTEXT),
        (_make_agreement_series(straddle_o, straddle_c, [100.5, 101.0, 100.2, 100.8, 100.1, 100.4]), CONTEXT),
        (_make_agreement_series(straddle_o, straddle_c, [99.5, 99.0, 99.8, 99.2, 99.9, 99.6]), CONTEXT),
        (_make_agreement_series([100.5] * 6, [101.5] * 6, quiet), CONTEXT),
        (_make_agreement_series([99.5] * 6, [98.5] * 6, quiet), CONTEXT),
        (_make_agreement_series(straddle_o, straddle_c, [far, far, far, far, 99.0, 99.5]), CONTEXT),
        (_make_agreement_series([101.0] * 6, [102.0] * 6, [far] * 6), CONTEXT),
        # Exactly MIN_PATHS_FOR_AGREEMENT (odd count) vs fewer than 5 paths (even and odd).
        (_make_agreement_series([99.5] * 5, [100.5] * 5, [100.5, 101.0, 100.2, 100.8, 100.1]), CONTEXT),
        (_make_agreement_series([101.0] * 4, [102.0] * 4, [100.5] * 4), CONTEXT),
        (_make_agreement_series([101.0] * 3, [102.0] * 3, [far] * 3), CONTEXT),
        (_make_agreement_series([101.0], [102.0], [100.5]), CONTEXT),
        # Zero-spread contexts (flat multi-bar and single-element).
        (_make_agreement_series(straddle_o, straddle_c, quiet), np.full(5, LAST)),
        (_make_agreement_series(straddle_o, straddle_c, quiet), np.array([LAST])),
        # Single-bar horizon where bar 0 is also the final bar.
        (_make_agreement_series(straddle_o, [100.5, 99.5, 100.2, 99.8, 100.1, 99.9],
                                [100.5, 99.5, 100.2, 99.8, 100.1, 99.9], horizon=1), CONTEXT),
    ]
    for series, context in cases:
        _assert_json_parity(_rust_agreement(series, context), agreement_report(series, context))


def test_summarize_forecast_parity_valid_horizon1_nonpositive_and_overflow():
    rng = np.random.default_rng(23)
    raw = rng.normal(loc=[100.0, 101.0, 99.0, 100.5, 10.0, 1000.0], scale=2.0, size=(2, 7, 5, 6))
    raw[0, 1, 2, 4] = -3.0  # ensure changed_values > 0
    result = _make_result(raw)
    _assert_json_parity(_rust_summary(result.raw_paths, result.repaired_paths), summarize_forecast(result))

    # Single path, 2-bar horizon (single return -> zero volatility).
    single = _make_result(np.tile(VALID_BAR, (1, 1, 2, 1)))
    _assert_json_parity(_rust_summary(single.raw_paths, single.repaired_paths), summarize_forecast(single))

    # Single-bar horizon -> volatility None with exact reason.
    h1 = _make_result(np.tile(VALID_BAR, (1, 3, 1, 1)))
    _assert_json_parity(_rust_summary(h1.raw_paths, h1.repaired_paths), summarize_forecast(h1))

    # Nonpositive close -> volatility None with exact reason.
    nonpos = np.tile(VALID_BAR, (1, 2, 3, 1))
    nonpos[0, 1, 1, 3] = 0.0
    nonpos[0, 1, 1, 2] = 0.0
    nonpos_res = _make_result(nonpos)
    _assert_json_parity(
        _rust_summary(nonpos_res.raw_paths, nonpos_res.repaired_paths),
        summarize_forecast(nonpos_res),
    )

    # Overflowing return volatility -> volatility None with "non-finite return volatility".
    huge = np.tile(VALID_BAR, (1, 1, 2, 1))
    huge[0, 0, 0, 3] = 1e-300
    huge[0, 0, 0, 2] = 1e-300
    huge[0, 0, 1, 3] = 1e300
    huge[0, 0, 1, 1] = 1e300
    huge_res = _make_result(huge)
    _assert_json_parity(
        _rust_summary(huge_res.raw_paths, huge_res.repaired_paths),
        summarize_forecast(huge_res),
    )


def test_native_checks_reject_invalid_shapes_nonfinite_and_oversized():
    valid = np.tile(VALID_BAR, (1, 2, 2, 1)).ravel().tolist()
    with pytest.raises(ValueError):
        _kronos_native.repair_report_json(valid, (0, 2, 2))
    with pytest.raises(ValueError):
        _kronos_native.repair_report_json(valid[:-1], (1, 2, 2))
    nan_vals = list(valid)
    nan_vals[3] = float("nan")
    with pytest.raises(ValueError):
        _kronos_native.repair_report_json(nan_vals, (1, 2, 2))

    with pytest.raises(ValueError):
        _kronos_native.agreement_report_json(valid, (2, 2), [])
    with pytest.raises(ValueError):
        _kronos_native.agreement_report_json(valid, (2, 2), [10.0, float("inf")])
    with pytest.raises(ValueError):
        _kronos_native.agreement_report_json(nan_vals, (2, 2), [10.0, 11.0])

    with pytest.raises(ValueError):
        _kronos_native.summarize_forecast_json(valid, valid[:-1], (1, 2, 2))
    with pytest.raises(ValueError):
        _kronos_native.summarize_forecast_json(nan_vals, valid, (1, 2, 2))
    # Oversized request (> MAX_PATH_VALUES = 2_000_000) is rejected before summarizing.
    oversized = [1.0] * (2_000_004)
    with pytest.raises(ValueError, match="path value limit"):
        _kronos_native.summarize_forecast_json(oversized, oversized, (1, 1, 333_334))


def test_min_paths_constant_matches_python_behavior():
    series = _make_agreement_series(
        [101.0] * (MIN_PATHS_FOR_AGREEMENT - 1),
        [102.0] * (MIN_PATHS_FOR_AGREEMENT - 1),
        [100.5] * (MIN_PATHS_FOR_AGREEMENT - 1),
    )
    report = _rust_agreement(series, CONTEXT)
    assert report["min_paths_for_agreement"] == MIN_PATHS_FOR_AGREEMENT
    assert report["paths_same_side_at_horizon"] is None
    assert report["first_bar_band_excludes_last_close"] is None
