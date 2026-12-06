from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_prices(path: Path, periods: int = 8, freq: str = "h") -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=periods, freq=freq)
    df = pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": np.linspace(100.0, 107.0, periods),
            "high": np.linspace(101.0, 108.0, periods),
            "low": np.linspace(99.0, 106.0, periods),
            "close": np.linspace(100.5, 107.5, periods),
            "volume": np.arange(1, periods + 1, dtype=float),
            "amount": np.arange(1, periods + 1, dtype=float) * 100.0,
        }
    )
    df.to_csv(path, index=False)
    return df


def test_data_contract_manifest_hashes_and_rejects_invalid_ohlc(tmp_path):
    from kronos_ops.data_contract import validate_market_csv

    csv_path = tmp_path / "prices.csv"
    df = _write_prices(csv_path)

    manifest = validate_market_csv(csv_path, expected_freq="h")

    assert manifest["path"] == str(csv_path.resolve())
    assert manifest["rows"] == len(df)
    assert manifest["timestamp_start"] == "2024-01-01T00:00:00"
    assert manifest["timestamp_end"] == "2024-01-01T07:00:00"
    assert len(manifest["sha256"]) == 64
    assert manifest["columns"][:6] == ["timestamps", "open", "high", "low", "close", "volume"]

    broken = df.copy()
    broken.loc[3, "high"] = broken.loc[3, "close"] - 10.0
    broken_path = tmp_path / "broken.csv"
    broken.to_csv(broken_path, index=False)

    with pytest.raises(ValueError, match="OHLC invariant"):
        validate_market_csv(broken_path, expected_freq="h")


def test_time_split_manifest_is_deterministic_and_rejects_overlap(tmp_path):
    from kronos_ops.split_manifest import build_time_split_manifest

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, periods=12)

    manifest = build_time_split_manifest(
        csv_path,
        train_end="2024-01-01 05:00:00",
        val_end="2024-01-01 10:00:00",
        lookback_window=3,
        predict_window=1,
    )

    assert manifest["splits"]["train"]["start"] == "2024-01-01T00:00:00"
    assert manifest["splits"]["train"]["end"] == "2024-01-01T05:00:00"
    assert manifest["splits"]["val"]["start"] == "2024-01-01T06:00:00"
    assert manifest["splits"]["test"]["start"] == "2024-01-01T11:00:00"
    assert manifest["lookback_window"] == 3
    assert manifest["predict_window"] == 1

    with pytest.raises(ValueError, match="train_end must be before val_end"):
        build_time_split_manifest(
            csv_path,
            train_end="2024-01-01 08:00:00",
            val_end="2024-01-01 05:00:00",
            lookback_window=3,
            predict_window=1,
        )

    with pytest.raises(ValueError, match="validation split has no usable windowed samples"):
        build_time_split_manifest(
            csv_path,
            train_end="2024-01-01 05:00:00",
            val_end="2024-01-01 08:00:00",
            lookback_window=3,
            predict_window=1,
        )


def test_custom_csv_dataset_supports_explicit_time_splits(tmp_path):
    from finetune_csv.finetune_base_model import CustomKlineDataset

    csv_path = tmp_path / "prices.csv"
    _write_prices(csv_path, periods=12)

    train_ds = CustomKlineDataset(
        data_path=str(csv_path),
        data_type="train",
        lookback_window=2,
        predict_window=1,
        split_mode="time",
        train_end_time="2024-01-01 05:00:00",
        val_end_time="2024-01-01 09:00:00",
    )
    val_ds = CustomKlineDataset(
        data_path=str(csv_path),
        data_type="val",
        lookback_window=2,
        predict_window=1,
        split_mode="time",
        train_end_time="2024-01-01 05:00:00",
        val_end_time="2024-01-01 09:00:00",
    )

    assert train_ds.timestamps.max() == pd.Timestamp("2024-01-01 05:00:00")
    assert val_ds.timestamps.iloc[val_ds.context_rows:].min() == pd.Timestamp("2024-01-01 06:00:00")
    assert len(train_ds) > 0
    assert len(val_ds) > 0


def test_offline_forecast_metrics_use_returns_and_direction():
    from kronos_ops.evaluation import compute_forecast_metrics

    actual = pd.DataFrame({"close": [100.0, 102.0, 101.0]})
    predicted = pd.DataFrame({"close": [100.0, 101.0, 103.0]})
    target_times = pd.date_range("2024-01-01 01:00:00", periods=3, freq="h")
    for frame in (actual, predicted):
        frame["origin_timestamp"] = pd.Timestamp("2024-01-01 00:00:00")
        frame["timestamps"] = target_times

    metrics = compute_forecast_metrics(predicted, actual, price_col="close")

    assert metrics["rows"] == 3
    assert metrics["mae_price"] == pytest.approx((0.0 + 1.0 + 2.0) / 3.0)
    assert metrics["directional_accuracy"] == pytest.approx(0.5)
    assert "mae_return" in metrics


def test_finetune_config_uses_environment_for_comet_secrets(monkeypatch):
    from finetune.config import Config

    monkeypatch.delenv("COMET_API_KEY", raising=False)
    cfg = Config()

    assert cfg.use_comet is False
    assert cfg.comet_config["api_key"] is None

    monkeypatch.setenv("COMET_API_KEY", "test-key")
    cfg = Config()

    assert cfg.comet_config["api_key"] == "test-key"


def test_config_loader_expands_environment_paths_and_time_split(tmp_path, monkeypatch):
    from finetune_csv.config_loader import CustomFinetuneConfig

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    monkeypatch.setenv("KRONOS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("KRONOS_OUTPUT_DIR", str(out_dir))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
data:
  data_path: "${KRONOS_DATA_DIR}/prices.csv"
  split_mode: time
  train_end_time: "2024-01-01 05:00:00"
  val_end_time: "2024-01-01 08:00:00"
model_paths:
  exp_name: "demo"
  base_path: "${KRONOS_OUTPUT_DIR}/finetune"
  pretrained_tokenizer: "NeoQuasar/Kronos-Tokenizer-base"
  pretrained_predictor: "NeoQuasar/Kronos-small"
  base_save_path: ""
  finetuned_tokenizer: ""
experiment:
  use_comet: false
training: {}
device: {}
""".strip(),
        encoding="utf-8",
    )

    cfg = CustomFinetuneConfig(str(config_path))

    assert cfg.data_path == str(data_dir / "prices.csv")
    assert cfg.base_save_path == str(out_dir / "finetune" / "demo")
    assert cfg.split_mode == "time"
    assert cfg.train_end_time == "2024-01-01 05:00:00"
    assert cfg.val_end_time == "2024-01-01 08:00:00"
