"""Execute the browser's pure metrics module; no source-text assertions."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

MODULE = Path(__file__).resolve().parents[1] / "webui/static/forecast_metrics.js"


def metrics(predicted, actual):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required to exercise the actual browser metrics module")
    payload = {
        "predictions": [{"timestamp": f"2026-10-24T0{i}:00:00", "close": value} for i, value in enumerate(predicted)],
        "actuals": [{"timestamp": f"2026-10-24T0{i}:00:00", "close": value} for i, value in enumerate(actual)],
    }
    result = subprocess.run([node, "-e", """
const {getPredictionQuality, formatForecastMetric} = require(process.argv[1]);
const input = JSON.parse(process.argv[2]);
const values = getPredictionQuality(input.predictions, input.actuals);
const rendered = values && Object.fromEntries(['mae', 'rmse', 'mape'].map(key => [key, formatForecastMetric(values[key], 2, values.reasons[key])]));
process.stdout.write(JSON.stringify({values, rendered}));
""", str(MODULE), json.dumps(payload)], capture_output=True, text=True, check=True, timeout=10)
    return json.loads(result.stdout)


def test_ordinary_client_metrics_remain_finite():
    result = metrics([13], [10])
    assert result["values"] == {"mae": 3, "rmse": 3, "mape": 30, "reasons": {"mae": None, "rmse": None, "mape": None}}
    assert result["rendered"]["mape"] == "30.00"


@pytest.mark.parametrize("actual", [0, 1e-308])
def test_zero_and_overflow_percentage_are_unavailable_not_infinity_or_zero(actual):
    result = metrics([13], [actual])
    assert result["values"]["mape"] is None
    assert result["rendered"]["mape"] == ("Undefined (zero actual)" if actual == 0 else "Unavailable (overflow)")
    assert result["values"]["reasons"]["mape"] == ("zero_actual" if actual == 0 else "overflow")
    assert "Infinity" not in result["rendered"]["mape"]
    assert result["values"]["mae"] == 13


def test_large_finite_prices_use_stable_rmse():
    result = metrics([1e200, 1e200], [0, 0])
    assert result["values"]["mae"] == 1e200
    assert result["values"]["rmse"] == pytest.approx(1e200)
    assert result["values"]["mape"] is None


def test_subtraction_overflow_is_unavailable():
    result = metrics([1e308], [-1e308])
    assert result["values"] == {"mae": None, "rmse": None, "mape": None,
                                "reasons": {"mae": "overflow", "rmse": "overflow", "mape": "overflow"}}
    assert all(value == "Unavailable (overflow)" for value in result["rendered"].values())


def test_incompatible_counts_are_not_truncated():
    assert metrics([13, 12], [10])["values"] is None


def test_zero_and_overflow_in_same_cohort_keep_both_causes():
    result = metrics([13, 13], [0, 1e-308])
    assert result["values"]["mape"] is None
    assert result["values"]["reasons"]["mape"] == "zero_actual_and_overflow"
    assert result["rendered"]["mape"] == "Undefined (zero actual and overflow)"
