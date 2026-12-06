"""Real local artifacts exercise planning and frozen checkpoint consumers."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from kronos_ops import experiment_matrix as matrix
from kronos_ops import research_training
from kronos_ops.config_hash import hash_mapping
from tests.test_core_numerics import tiny_pair


@pytest.fixture
def study(tmp_path):
    torch.manual_seed(119)
    model, tokenizer = tiny_pair()
    model.save_pretrained(tmp_path / "predictor")
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    times = pd.date_range("2025-01-01T00:05:00Z", periods=160, freq="5min")
    price = 100 + np.sin(np.arange(160) / 8)
    pd.DataFrame({"timestamps": times, "open": price, "high": price + .2,
                  "low": price - .2, "close": price}).to_csv(tmp_path / "bars.csv", index=False)
    config = {
        "schema_version": 1, "study_id": "synthetic-boundary-controls",
        "data": {"path": "bars.csv", "synthetic": True, "as_of": times[-1].isoformat(), "contract": {
            "instrument": "XAUUSD", "market_type": "cfd", "feed": "synthetic fixture",
            "source": "generated test bars", "rights_reference": "self-generated",
            "quote_convention": "mid", "price_unit": "synthetic USD", "timezone": "UTC",
            "bar_timestamp": "close", "bar_interval": "5min", "volume": "absent", "amount": "absent",
            "missing_feature_encoding": "zero_sentinel"}},
        "model_paths": {"tokenizer": "tokenizer", "predictor": "predictor"},
        "timeframes": {"M5": [2]}, "modes": ["pretrained"], "seeds": [11],
        "strategies": [{"name": "momentum", "parameters": {"lookback": 2, "min_confidence": .5}}],
        "context": {"rolling_window": 2}, "factor_sources": [],
        "splits": {"holdout_start": times[140].isoformat(), "train_size": 64, "calibration_size": 16,
                   "validation_size": 16, "step_size": 16, "embargo": 2, "mode": "rolling", "max_folds": 1},
        "training": {"lookback": 3, "batch_size": 8, "epochs": 1, "device": "cuda:0"},
        "forecast": {"sample_count": 2, "origin_stride": 4, "drift_window": 2},
        "execution": {"quote_mode": "constant_spread", "source_quote_basis": "mid", "spread": .1},
        "risk": {"initial_capital": 10000, "risk_per_trade": .01, "max_gross_exposure": 1,
                 "max_drawdown": .5, "daily_loss_limit": .5},
        "selection": {"min_trades_per_fold": 0, "min_total_trades": 0},
    }
    path = tmp_path / "study.json"
    path.write_text(json.dumps(config))
    return path, config


def test_plan_is_cuda_free_and_binds_complete_design_sources_and_safe_fold_hashes(study, monkeypatch):
    path, _ = study
    config = matrix.load_study_config(path)
    config["modes"] = ["pretrained", "lora", "full"]
    config["seeds"] = [11, 29]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    plan, prepared = matrix.prepare_study(config)
    assert plan["model_fold_runs"] == 6
    assert plan["trial_count"] == 6
    assert {variant["mode"] for variant in plan["variants"]} == {"pretrained", "lora", "full"}
    fold = plan["scopes"][0]["plan"]["folds"][0]
    assert fold["source_fold"] > fold["fold"] == 0
    assert fold["fold_hash"] == hash_mapping({key: value for key, value in fold.items() if key != "fold_hash"})
    assert max(fold["validation_region_indices"]) < min(plan["scopes"][0]["plan"]["holdout_indices"])
    assert plan["implementation_identity"]["source_sha256"]["kronos_ops.experiment_matrix"]
    original = pd.read_csv(config["data"]["path"])
    original.loc[159, ["open", "high", "low", "close"]] += 1
    original.to_csv(config["data"]["path"], index=False)
    changed, _ = matrix.prepare_study(config)
    assert changed["study_hash"] != plan["study_hash"]
    assert changed["scopes"] == plan["scopes"]
    assert len(prepared["frames"]["M5"]) == 160


def test_module_provenance_accepts_hardlinked_install_and_detects_changed_bytes(tmp_path, monkeypatch):
    baseline = matrix._implementation_identity()
    cached = tmp_path / "cached.py"
    installed = tmp_path / "installed.py"
    cached.write_bytes(Path(matrix.__file__).read_bytes())
    os.link(cached, installed)
    original_find_spec = matrix.find_spec
    monkeypatch.setattr(matrix, "find_spec", lambda name:
                        SimpleNamespace(origin=str(installed)) if name == matrix.__name__
                        else original_find_spec(name))
    assert matrix._implementation_identity() == baseline
    cached.write_bytes(b"changed installed module bytes")
    changed = matrix._implementation_identity()
    assert changed["source_sha256"][matrix.__name__] != baseline["source_sha256"][matrix.__name__]


def test_invalid_execution_and_matrix_budget_fail_before_gpu(study):
    path, _ = study
    config = matrix.load_study_config(path)
    config["execution"]["source_quote_basis"] = "bid"
    with pytest.raises(ValueError, match="quote basis"):
        matrix.prepare_study(config)
    config["execution"]["source_quote_basis"] = "mid"
    config["seeds"] = [11, 29]
    config["max_model_runs"] = 1
    with pytest.raises(ValueError, match="exceeding max_model_runs"):
        matrix.prepare_study(config)


@pytest.mark.parametrize("change", ["cpu", "duplicates", "missing_synthetic"])
def test_explicit_design_rejects_ambiguous_or_cpu_training(study, change):
    path, config = study
    if change == "cpu":
        config["training"]["device"] = "cpu"
    elif change == "duplicates":
        config["seeds"] = [11, 11]
    else:
        del config["data"]["synthetic"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        matrix.load_study_config(path)


def test_timeframe_override_is_a_distinct_frozen_strategy_not_a_global_mutation():
    strategy = {"name": "trend", "parameters": {"require_confirmation": True},
                "parameters_by_timeframe": {"H4": {"require_confirmation": False}}}
    assert matrix._strategy_for_timeframe(strategy, "H4")["parameters"] == {"require_confirmation": False}
    assert matrix._strategy_for_timeframe(strategy, "M5")["parameters"] == {"require_confirmation": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA research inference required")
@pytest.mark.parametrize("failure", ["checkpoint_changed", "validation_failed"])
def test_real_forecast_checkpoint_switch_and_later_failure_preserve_completed_gpu_usage(study, tmp_path, monkeypatch, failure):
    path, _ = study
    config = matrix.load_study_config(path)
    original_forecast = research_training.forecast_research_origins
    completed = []

    def forecast(*args, **kwargs):
        if completed and failure == "validation_failed":
            raise RuntimeError("synthetic later-phase failure")
        output = original_forecast(*args, **kwargs)
        completed.append(output)
        if len(completed) == 1 and failure == "checkpoint_changed":
            torch.manual_seed(823)
            replacement, _ = tiny_pair()
            replacement.save_pretrained(config["model_paths"]["predictor"])
        return output

    monkeypatch.setattr(research_training, "forecast_research_origins", forecast)
    report = matrix.run_study(config, tmp_path / "run")
    assert report["status"] == "incomplete"
    assert report["selection"]["selected_trial_ids"] == []
    assert report["trials"][0]["folds"] == []
    assert report["compute"]["measured"] is True
    assert report["compute"]["elapsed_seconds"] >= completed[0]["gpu"]["elapsed_seconds"] > 0
    assert len(completed) == (2 if failure == "checkpoint_changed" else 1)
    errors = " ".join(report["trials"][0]["errors"])
    assert ("checkpoint identity differs" if failure == "checkpoint_changed" else "later-phase failure") in errors
