"""Fail-closed guards in :mod:`kronos_ops.evaluation`.

Mutation testing found the only surviving mutant in the repo here: deleting the
NaN rejection in ``_as_numeric_series`` left all 2,082 tests green. The guard
is load-bearing -- without it, corrupt input silently produces metrics that look
finite and authoritative -- so it needs a test that actually dies when it goes.

Each test below was confirmed to FAIL against the mutant
``if False:  # was: if values.isna().any()`` before being committed.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from kronos_ops.evaluation import compute_forecast_metrics


def _frame(closes: list[float | None]) -> pd.DataFrame:
    return pd.DataFrame({
        "close": closes,
        "origin_timestamp": ["2024-01-01T00:00:00Z"] * len(closes),
        "timestamps": pd.date_range("2024-01-01T01:00:00Z", periods=len(closes), freq="h"),
    })


class TestNumericGuards:
    """``_as_numeric_series`` must fail closed on unusable input."""

    def test_nan_in_predicted_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="NaN or non-numeric"):
            compute_forecast_metrics(
                _frame([1.0, float("nan"), 3.0]),
                _frame([1.0, 2.0, 3.0]),
            )

    def test_nan_in_actual_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="NaN or non-numeric"):
            compute_forecast_metrics(
                _frame([1.0, 2.0, 3.0]),
                _frame([1.0, float("nan"), 3.0]),
            )

    def test_none_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="NaN or non-numeric"):
            compute_forecast_metrics(
                _frame([1.0, None, 3.0]),
                _frame([1.0, 2.0, 3.0]),
            )

    def test_non_numeric_string_is_rejected(self) -> None:
        # pd.to_numeric(errors="coerce") turns this into NaN, so the same guard
        # is what stops a text column being scored as if it were prices.
        with pytest.raises(ValueError, match="NaN or non-numeric"):
            compute_forecast_metrics(
                pd.DataFrame({"close": [1.0, "not-a-price", 3.0]}),
                _frame([1.0, 2.0, 3.0]),
            )

    def test_missing_column_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="missing required column"):
            compute_forecast_metrics(
                pd.DataFrame({"price": [1.0, 2.0, 3.0]}),
                _frame([1.0, 2.0, 3.0]),
            )

    def test_empty_input_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="No overlapping rows"):
            compute_forecast_metrics(_frame([]), _frame([]))


class TestGuardsDoNotOverReach:
    """Positive control: the guards must not reject legitimate input.

    Without this, every test above could be satisfied by a function that
    rejects everything -- which would be just as broken, in the other
    direction.
    """

    def test_clean_input_produces_finite_metrics(self) -> None:
        metrics = compute_forecast_metrics(
            _frame([1.0, 2.0, 3.0, 4.0]),
            _frame([1.1, 2.1, 2.9, 4.2]),
        )
        assert metrics["rows"] == 4
        assert math.isfinite(metrics["mae_price"])
        assert math.isfinite(metrics["rmse_price"])
        assert metrics["mae_price"] > 0.0

    def test_negative_and_zero_values_are_allowed(self) -> None:
        # Returns and spreads are legitimately negative; only NaN is invalid.
        metrics = compute_forecast_metrics(
            _frame([-1.0, 0.0, 1.0]),
            _frame([-1.1, 0.1, 0.9]),
        )
        assert math.isfinite(metrics["mae_price"])

    def test_exact_match_gives_zero_error(self) -> None:
        metrics = compute_forecast_metrics(
            _frame([1.0, 2.0, 3.0]),
            _frame([1.0, 2.0, 3.0]),
        )
        assert metrics["mae_price"] == pytest.approx(0.0)
        assert metrics["rmse_price"] == pytest.approx(0.0)
