"""Synthetic local-checkpoint tests; CUDA integration never downloads market data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from finetune.utils.adapters import LowRankLinear, export_inference, inject_adapters
from finetune_csv.finetune_base_model import create_dataloaders
from kronos_ops import research_training as research
from tests.test_core_numerics import tiny_pair


@pytest.fixture
def bars():
    price = 100 + np.arange(100, dtype=float) * .1
    contract = {
        "instrument": "XAUUSD", "market_type": "cfd", "feed": "synthetic test fixture",
        "quote_convention": "mid", "price_unit": "synthetic USD",
        "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "5min",
        "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
    }
    frame = pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=100, freq="5min", tz="UTC"),
        "open": price, "high": price + 2, "low": price - 2, "close": price + 1,
        "volume": np.zeros(100), "amount": np.zeros(100),
    })
    frame.attrs["data_contract"] = contract
    return frame


@pytest.fixture
def fold():
    return {"fold": 0, "train_indices": list(range(58)), "train_region_indices": list(range(60)),
            "calibration_indices": list(range(62, 70)), "calibration_region_indices": list(range(62, 72)),
            "validation_indices": list(range(74, 83)), "validation_region_indices": list(range(74, 85)),
            "holdout_indices": list(range(90, 98)), "holdout_region_indices": list(range(90, 100))}


@pytest.fixture
def checkpoints(tmp_path):
    torch.manual_seed(119)
    model, tokenizer = tiny_pair()
    paths = {"tokenizer": str(tmp_path / "tokenizer"), "predictor": str(tmp_path / "predictor")}
    tokenizer.save_pretrained(paths["tokenizer"])
    model.save_pretrained(paths["predictor"])
    return paths


def variant(mode="pretrained", seed=11):
    return {"id": "synthetic", "timeframe": "M5", "horizon": 2, "mode": mode, "seed": seed}


def training(**changes):
    return dict({"lookback": 3, "batch_size": 8, "epochs": 1, "adapter_rank": 0}, **changes)


@pytest.mark.parametrize("device", ["cpu", "mps", "meta"])
def test_training_and_inference_reject_non_cuda(device, tmp_path):
    with pytest.raises(ValueError, match="CUDA-only"):
        research.run_research_training(None, {}, {}, variant("full"), {}, {"device": device}, tmp_path)
    with pytest.raises(ValueError, match="CUDA-only"):
        research.forecast_research_origins(None, [3], 2, {}, lookback=3, sample_count=2, seed=1, device=device)


def test_missing_cuda_never_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cannot fall back"):
        research.run_research_training(None, {}, {}, variant("full"), {}, {}, tmp_path)
    with pytest.raises(RuntimeError, match="cannot fall back"):
        research.forecast_research_origins(None, [3], 2, {}, lookback=3, sample_count=2, seed=1)


@pytest.mark.parametrize("path", ["NeoQuasar/Kronos-small", "https://example.com/model", "", None])
def test_remote_or_missing_model_paths_rejected(path):
    with pytest.raises(ValueError, match="local checkpoint"):
        research.inspect_research_checkpoints({"tokenizer": path, "predictor": path})


def test_local_directory_without_weights_rejected(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="model.safetensors"):
        research.inspect_research_checkpoints({"tokenizer": tmp_path, "predictor": tmp_path})


def test_pretrained_is_honestly_not_optimized(bars, fold, checkpoints, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def unexpected(*args, **kwargs):
        pytest.fail("Pretrained bookkeeping must not load models, optimize, or measure CUDA")
    monkeypatch.setattr(research, "_load_models", unexpected)
    monkeypatch.setattr(research, "_gpu_measurement", unexpected)
    output = tmp_path / "not-created"
    result = research.run_research_training(bars, bars.attrs["data_contract"], fold, variant(),
                                            checkpoints, training(), output)
    manifest = result["training_manifest"]
    assert manifest["optimized"] is False
    assert manifest["best_validation_loss"] is None
    assert manifest["inner_fit_indices"] == manifest["inner_validation_indices"] == []
    assert "no optimizer" in manifest["optimization_skipped"]
    assert result["gpu"]["measured"] is False
    assert all(result["gpu"][key] is None for key in
               ("elapsed_seconds", "peak_allocated_bytes", "peak_reserved_bytes"))
    assert result["model_paths"] == checkpoints
    assert not output.exists()


def test_seed_checkpoint_and_train_data_bind_identity(bars, fold, checkpoints, tmp_path):
    def run(frame, seed=11):
        return research.run_research_training(frame, frame.attrs["data_contract"], fold, variant(seed=seed),
                                              checkpoints, training(), tmp_path)
    first, other_seed = run(bars), run(bars, seed=12)
    assert first["checkpoint_identity"] == other_seed["checkpoint_identity"]
    assert first["training_manifest"]["run_identity"] != other_seed["training_manifest"]["run_identity"]
    outside = bars.copy()
    outside.loc[60:, "close"] = 1e10
    assert run(outside)["training_manifest"]["run_identity"] == first["training_manifest"]["run_identity"]
    inside = bars.copy()
    inside.loc[3, "close"] += .1
    assert run(inside)["training_manifest"]["run_identity"] != first["training_manifest"]["run_identity"]
    paths, identity = research._local_models(checkpoints)
    _, model = research._load_models(paths, identity)
    with torch.no_grad():
        next(model.parameters()).add_(.01)
    model.save_pretrained(paths["predictor"])
    assert run(bars)["checkpoint_identity"] != first["checkpoint_identity"]


def _real_datasets(frame, fold, directory):
    directory.mkdir()
    settings = research._settings(training(), "full")
    selected, partition = research._training_partition(
        frame, frame.attrs["data_contract"], fold, settings, 2, optimized=True,
    )
    path = directory / "inner.csv"
    selected.to_csv(path, index=False)
    config = research._trainer_config(path, frame.attrs["data_contract"], partition, frame, settings, 2, 11)
    return create_dataloaders(config), partition, path


def test_real_csv_datasets_exclude_outer_regions_and_inner_boundary(bars, fold, tmp_path):
    loaders, partition, path = _real_datasets(bars, fold, tmp_path / "first")
    _, _, fitting, validation, _, _ = loaders
    assert partition["train_region_indices"] == list(range(60))
    assert partition["inner_fit_indices"] == list(range(48))
    assert partition["inner_validation_indices"] == list(range(48, 60))
    serialized = pd.read_csv(path)
    assert len(serialized) == 60
    assert "volume" not in serialized and "amount" not in serialized
    assert fitting.absent_features == validation.absent_features == ["volume", "amount"]
    assert fitting.observed_feature_indices == [0, 1, 2, 3]
    assert fitting.timestamps.max() < validation.timestamps.min()
    assert validation.timestamps.max() < bars.timestamps.iloc[62]
    assert len(fitting) == 48 - 6 + 1 and len(validation) == 12 - 6 + 1
    assert not fitting[0][0][:, 4:].any()
    # Mutating inner validation cannot alter fitting windows or their normalization.
    changed = bars.copy()
    changed.loc[48:59, ["open", "high", "low", "close"]] += 10000
    others, _, _ = _real_datasets(changed, fold, tmp_path / "changed")
    for index in range(len(fitting)):
        torch.testing.assert_close(fitting[index][0], others[2][index][0], rtol=0, atol=0)
        torch.testing.assert_close(fitting[index][1], others[2][index][1], rtol=0, atol=0)


@pytest.mark.parametrize("region", ["calibration", "validation", "holdout"])
def test_training_rejects_region_overlap(bars, fold, region):
    invalid = dict(fold, **{region + "_region_indices": [59, 60]})
    with pytest.raises(ValueError, match=region):
        research.plan_training_partition(bars, invalid, variant("full"), training())


def test_training_rejects_disconnected_or_too_short_regions(bars, fold):
    invalid = dict(fold, train_region_indices=[0, 1, 3, 4])
    with pytest.raises(ValueError, match="contiguous"):
        research.plan_training_partition(bars, invalid, variant("full"), training())
    with pytest.raises(ValueError, match="at least"):
        research.plan_training_partition(bars, fold, variant("full"), training(lookback=11))
    with pytest.raises(ValueError, match="complete training batch"):
        research.plan_training_partition(bars, fold, variant("full"), training(batch_size=100))


def test_fallback_train_origins_are_conservative_and_preflight_has_no_cuda(bars, fold, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fallback = {key: value for key, value in fold.items() if key != "train_region_indices"}
    result = research.plan_training_partition(bars, fallback, variant("full"), training())
    assert result["train_region_indices"] == list(range(58))
    assert result["minimum_rows_per_inner_partition"] == 6
    assert result["minimum_fit_rows"] == 13
    assert result["settings"]["tokenizer_policy"] == "frozen"


def test_absent_volume_is_not_silently_erased(bars, fold):
    invalid = bars.copy()
    invalid.loc[10, "volume"] = 1
    with pytest.raises(ValueError, match="zero sentinels"):
        research.plan_training_partition(invalid, fold, variant("full"), training())
    invalid = bars.drop(columns="volume")
    invalid.attrs["data_contract"] = dict(bars.attrs["data_contract"], volume="tick_count")
    with pytest.raises(ValueError, match="Observed volume"):
        research.plan_training_partition(invalid, fold, variant("full"), training())


@pytest.mark.parametrize("mode", ["pretrained", "lora", "full"])
def test_common_settings_activate_only_the_requested_training_mode(mode):
    settings = research._settings(
        {"tokenizer_policy": "full", "adapter_rank": 2, "adapter_alpha": 4.}, mode,
    )
    assert settings["tokenizer_policy"] == ("full" if mode == "full" else "frozen")
    assert settings["adapter_rank"] == (2 if mode == "lora" else 0)
    assert settings["adapter_alpha"] == (4. if mode == "lora" else 1.)


def test_pretrained_manifest_records_requested_and_effective_policy(bars, fold, checkpoints, tmp_path):
    result = research.run_research_training(
        bars, bars.attrs["data_contract"], fold, variant(), checkpoints,
        training(tokenizer_policy="full", adapter_rank=2, adapter_alpha=4.), tmp_path,
    )
    manifest = result["training_manifest"]
    assert manifest["requested_tokenizer_policy"] == "full"
    assert manifest["tokenizer_policy"] == "frozen"
    assert manifest["settings"]["adapter_rank"] == 0
    assert manifest["optimized"] is False


def test_exported_adapter_reconstructs_real_inference_weights(checkpoints, tmp_path):
    paths, identity = research._local_models(checkpoints)
    _, model = research._load_models(paths, identity)
    inject_adapters(model, {"adapter_rank": 2, "adapter_alpha": 3.})
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowRankLinear):
                module.b.fill_(.07)
    model.eval()
    tokens = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        expected = model(tokens, tokens, use_teacher_forcing=True, s1_targets=tokens)
    export = tmp_path / "merged"
    export_inference(model, export)
    merged_paths, merged_identity = research._local_models(dict(paths, predictor=str(export)))
    _, reconstructed = research._load_models(merged_paths, merged_identity)
    reconstructed.eval()
    assert not any(isinstance(module, LowRankLinear) for module in reconstructed.modules())
    with torch.no_grad():
        actual = reconstructed(tokens, tokens, use_teacher_forcing=True, s1_targets=tokens)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
    assert "adapter.safetensors" in merged_identity["predictor"]["files"]
    lineage_path = export / "adapter_lineage.json"
    lineage = json.loads(lineage_path.read_text())
    lineage["merged_state_sha256"] = "0" * 64
    lineage_path.write_text(json.dumps(lineage))
    altered_paths, altered_identity = research._local_models(merged_paths)
    with pytest.raises(ValueError, match="adapter lineage"):
        research._load_models(altered_paths, altered_identity)


def test_origins_enforce_history_and_calendar_boundaries(bars):
    stamps = research._timestamps(bars)
    assert research._origin_positions(stamps, [stamps[5], stamps[10]], 3, 2) == [5, 10]
    for origins in ([1], [98], [3, 3], [5, 4], [True], ["2024-01-01"]):
        with pytest.raises(ValueError):
            research._origin_positions(stamps, origins, 3, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual research inference requires CUDA")
@pytest.mark.parametrize("conditioned", [False, True])
def test_cuda_forecast_future_prices_never_enter_model(bars, checkpoints, conditioned):
    if conditioned:
        model = research.Kronos.from_pretrained(checkpoints["predictor"], local_files_only=True)
        model.configure_timeframes(["M5"])
        model.save_pretrained(checkpoints["predictor"])
    kwargs = dict(lookback=3, sample_count=4, seed=73, timeframe="M5")
    first = research.forecast_research_origins(bars, [65], 2, checkpoints, **kwargs)
    changed = bars.copy()
    changed.loc[66:, ["open", "high", "low", "close", "volume", "amount"]] = np.nan
    second = research.forecast_research_origins(changed, [65], 2, checkpoints, **kwargs)
    np.testing.assert_array_equal(first["samples"], second["samples"])
    pd.testing.assert_frame_equal(first["predictions"], second["predictions"])
    assert first["metadata"]["forecast_identity"] == second["metadata"]["forecast_identity"]
    assert first["samples"].shape == (1, 4)
    assert first["gpu"]["peak_allocated_bytes"] > 0
    assert first["gpu"]["peak_reserved_bytes"] >= first["gpu"]["peak_allocated_bytes"]
    assert first["gpu"]["elapsed_seconds"] > 0
    assert first["metadata"]["forecast_results"][0]["series"][0]["imputed"] == []
    assert first["metadata"]["timeframe"] == "M5"
    assert first["metadata"]["timeframe_conditioned"] is conditioned
    receipt = first["metadata"]["forecast_results"][0]
    assert receipt["declared_provenance"]["timeframe"] == "M5"
    assert ("conditioning" in receipt) is conditioned
    if conditioned:
        with pytest.raises(ValueError, match="timeframe"):
            research.forecast_research_origins(bars, [65], 2, checkpoints, lookback=3, sample_count=4, seed=73)
    else:
        unlabelled = research.forecast_research_origins(
            bars, [65], 2, checkpoints, lookback=3, sample_count=4, seed=73)
        np.testing.assert_array_equal(first["samples"], unlabelled["samples"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual existing trainers require CUDA")
@pytest.mark.parametrize("mode,policy", [("lora", "frozen"), ("full", "full")])
def test_cuda_existing_trainers_export_usable_best_checkpoints(bars, fold, checkpoints, tmp_path, mode, policy):
    settings = training(adapter_rank=2 if mode == "lora" else 0, tokenizer_policy=policy)
    result = research.run_research_training(bars, bars.attrs["data_contract"], fold, variant(mode),
                                            checkpoints, settings, tmp_path / "runs")
    manifest = result["training_manifest"]
    assert manifest["optimized"] is True
    assert np.isfinite(manifest["best_validation_loss"])
    assert result["checkpoint_identity"]["predictor"] != manifest["source_checkpoint_identity"]["predictor"]
    assert set(manifest["inner_fit_indices"]).isdisjoint(manifest["inner_validation_indices"])
    assert not list((tmp_path / "runs").rglob("train-only.csv"))
    if mode == "lora":
        assert Path(result["predictor_path"], "adapter_lineage.json").is_file()
        assert result["tokenizer_path"] == checkpoints["tokenizer"]
        assert manifest["tokenizer_best_validation_loss"] is None
    else:
        assert result["tokenizer_path"] != checkpoints["tokenizer"]
        assert np.isfinite(manifest["tokenizer_best_validation_loss"])
    forecast = research.forecast_research_origins(bars, [74], 2, result["model_paths"],
                                                 lookback=3, sample_count=2, seed=11)
    assert forecast["samples"].shape == (1, 2)
    assert np.isfinite(forecast["samples"]).all()
