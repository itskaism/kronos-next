"""The CSV trainer refuses windows longer than the context the predictor is used with.

Each training window holds lookback_window + predict_window + 1 rows; inference attends to at most
max_context of them.
"""
from pathlib import Path

import pytest
import yaml

from finetune_csv.config_loader import CustomFinetuneConfig

ROOT = Path(__file__).resolve().parents[1]


def load(tmp_path, **data):
    config = {"data": {"data_path": "prices.csv", **data}, "model_paths": {"base_save_path": str(tmp_path)}, "experiment": {},
              "training": {}, "device": {}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return CustomFinetuneConfig(str(path))


def test_a_window_longer_than_max_context_is_refused(tmp_path):
    with pytest.raises(ValueError, match="max_context") as error:
        load(tmp_path, lookback_window=512, predict_window=48, max_context=512)
    assert "561" in str(error.value) and "463" in str(error.value)


@pytest.mark.parametrize("data", [
    {}, {"lookback_window": 463, "predict_window": 48, "max_context": 512},
    {"lookback_window": 90, "predict_window": 10, "max_context": 512},
])
def test_windows_that_fit_are_accepted(tmp_path, data):
    config = load(tmp_path, **data)
    assert config.lookback_window + config.predict_window + 1 <= config.max_context


def test_the_shipped_xauusd_config_fits_its_context():
    data = yaml.safe_load((ROOT / "finetune_csv" / "configs" / "config_xauusd.yaml").read_text())["data"]
    assert data["lookback_window"] + data["predict_window"] + 1 <= data["max_context"]
