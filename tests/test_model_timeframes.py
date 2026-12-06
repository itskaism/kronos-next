"""Real tiny-module conditioning contracts; optimization tests require CUDA."""
import copy
import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from finetune.utils.adapters import export_inference, inject_adapters
from finetune.utils.exact_resume import ExactResume, architecture_identity, file_digest
from model import Kronos, KronosPredictor
from model.kronos import auto_regressive_inference
from model.onnx_backend import export_onnx_bundle, load_local_checkpoint
from model.timeframes import TIMEFRAME_IDS, TIMEFRAME_NAMES, timeframe_id, validate_timeframes
from tests.test_core_numerics import tiny_pair
from tests.test_core_paths_cache import frame_inputs, inputs, timestamp_features
from tests.test_training_resume import assert_equal, latest


def conditioned_stamps(stamps, names):
    ids = stamps.new_tensor([timeframe_id(name) for name in names])
    return torch.cat((stamps, ids[:, None, None].expand(-1, stamps.shape[1], 1)), dim=-1)


def test_registry_is_immutable_and_subset_ids_are_global():
    assert tuple(TIMEFRAME_IDS) == TIMEFRAME_NAMES
    assert timeframe_id("H1") == 4 and timeframe_id("MN1") == 8
    assert validate_timeframes(["MN1", "H1"]) == ("MN1", "H1")
    with pytest.raises(TypeError):
        TIMEFRAME_IDS["H1"] = 0
    for invalid in (None, "H1", ["h1"], ["H1", "H1"], [1], ["D2"]):
        with pytest.raises(ValueError):
            validate_timeframes(invalid)


@torch.no_grad()
@pytest.mark.parametrize("method", ["forward", "decode_s1", "decode_s1_last", "decode_s1_cached"])
def test_zero_conditioning_preserves_legacy_outputs_exactly(method):
    torch.manual_seed(19)
    legacy, _ = tiny_pair()
    legacy.eval()
    model = copy.deepcopy(legacy)
    rng = torch.random.get_rng_state().clone()
    model.configure_timeframes(["H1", "MN1"])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert model.timeframe_embedding.weight.shape == (9, model.d_model)
    assert torch.count_nonzero(model.timeframe_embedding.weight) == 0
    pre, post = torch.randint(0, 4, (2, 2, 5))
    stamps = timestamp_features(2, 5)
    enriched = conditioned_stamps(stamps, ["H1", "MN1"])
    kwargs = {"use_teacher_forcing": True, "s1_targets": pre} if method == "forward" else {}
    if method == "decode_s1_cached":
        kwargs = {"cache": None, "capacity": 5}
    expected = getattr(legacy, method)(pre, post, stamps, **kwargs)
    actual = getattr(model, method)(pre, post, enriched, **kwargs)
    for left, right in zip(expected[:2], actual[:2]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert model.configure_timeframes(["H1", "MN1"]) is model
    for invalid in ([], ["M1"], ["H1", "H1"]):
        with pytest.raises(ValueError):
            model.configure_timeframes(invalid)


@torch.no_grad()
def test_nonzero_conditioning_changes_both_heads_and_all_decode_paths():
    torch.manual_seed(20)
    model, _ = tiny_pair()
    model.configure_timeframes(["H1", "MN1"]).eval()
    model.timeframe_embedding.weight[8].copy_(torch.linspace(-1, 1, model.d_model))
    pre, post = torch.randint(0, 4, (2, 1, 5))
    stamps = timestamp_features(1, 5)
    hourly, monthly = [conditioned_stamps(stamps, [name]) for name in ("H1", "MN1")]
    original = model(pre, post, hourly, use_teacher_forcing=True, s1_targets=pre)
    changed = model(pre, post, monthly, use_teacher_forcing=True, s1_targets=pre)
    assert all(not torch.equal(a, b) for a, b in zip(original, changed))
    logits, context = model.decode_s1(pre, post, monthly)
    torch.testing.assert_close(logits, changed[0], rtol=0, atol=0)
    torch.testing.assert_close(model.decode_s2(context, pre), changed[1], rtol=0, atol=0)
    final, last_context = model.decode_s1_last(pre, post, monthly)
    torch.testing.assert_close(final, logits[:, -1:], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(last_context, context, rtol=0, atol=0)
    cache = None
    for end in range(2, 6):
        start = 0 if cache is None else end - 1
        actual, hidden, cache = model.decode_s1_cached(pre[:, start:end], post[:, start:end], monthly[:, start:end], cache, 5)
        expected, full = model.decode_s1(pre[:, :end], post[:, :end], monthly[:, :end])
        torch.testing.assert_close(actual, expected[:, -1:], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(hidden, full, rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="identity mismatch"):
        model.decode_s1_cached(pre[:, :1], post[:, :1], hourly[:, :1], cache, 6)


@pytest.mark.parametrize("method", ["forward", "decode_s1", "decode_s1_last", "decode_s1_cached"])
@pytest.mark.parametrize("invalid", ["missing", "legacy", "fractional", "nonfinite", "unsupported", "mixed"])
def test_all_forward_paths_reject_invalid_conditioning(method, invalid):
    model, _ = tiny_pair()
    model.configure_timeframes(["H1", "MN1"]).eval()
    ids = torch.zeros((1, 3), dtype=torch.long)
    stamp = conditioned_stamps(timestamp_features(1, 3), ["H1"])
    if invalid == "missing":
        stamp = None
    elif invalid == "legacy":
        stamp = stamp[..., :5]
    else:
        stamp[0, 0, 5] = {"fractional": 4.5, "nonfinite": float("nan"), "unsupported": 0, "mixed": 8}[invalid]
    kwargs = {"cache": None, "capacity": 3} if method == "decode_s1_cached" else {}
    with pytest.raises(ValueError):
        getattr(model, method)(ids, ids, stamp, **kwargs)


@pytest.mark.parametrize("history,horizon", [(2, 2), (3, 7)])
def test_conditioned_generation_cache_equivalence_and_legacy_parity(history, horizon):
    torch.manual_seed(21)
    legacy, tokenizer = tiny_pair()
    legacy.eval()
    tokenizer.eval()
    model = copy.deepcopy(legacy).configure_timeframes(TIMEFRAME_NAMES)
    x, xs, ys = inputs(2, history, horizon)
    stamps = [conditioned_stamps(stamp, ["H1", "MN1"]) for stamp in (xs, ys)]
    kwargs = dict(max_context=4, pred_len=horizon, sample_count=3, seed=27)
    baseline = auto_regressive_inference(tokenizer, legacy, x, xs, ys, **kwargs)
    initial = auto_regressive_inference(tokenizer, model, x, *stamps, **kwargs)
    np.testing.assert_array_equal(initial, baseline)
    with torch.no_grad():
        model.timeframe_embedding.weight[8].copy_(torch.linspace(-1, 1, model.d_model))
    oracle = auto_regressive_inference(tokenizer, model, x, *stamps, **kwargs)
    cached = auto_regressive_inference(tokenizer, model, x, *stamps, **kwargs, use_cache=True)
    np.testing.assert_allclose(cached, oracle, rtol=2e-5, atol=2e-6)
    invalid_future = stamps[1].clone()
    invalid_future[0, :, 5] = 8
    with pytest.raises(ValueError, match="must match"):
        auto_regressive_inference(tokenizer, model, x, stamps[0], invalid_future, **kwargs)


def test_predictor_requires_labels_and_records_conditioning_identity():
    model, tokenizer = tiny_pair()
    model.configure_timeframes(["H1", "MN1"])
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frame, xt, yt = frame_inputs()
    for invalid in (None, "M1", "h1", 4):
        with pytest.raises(ValueError):
            predictor.predict(frame, xt, yt, 2, timeframe=invalid, verbose=False)
    result = predictor.forecast_batch([frame, frame], [xt, xt], [yt, yt], 2,
                                      timeframes=["H1", "MN1"], seed=7, verbose=False, use_cache=True)
    assert result.metadata["conditioning"]["timeframes"] == ["H1", "MN1"]
    assert [series["timeframe_id"] for series in result.metadata["series"]] == [4, 8]
    assert result.metadata["checkpoints"]["model"]["conditioning"]["registry"]["MN1"] == 8
    for invalid in (None, ["H1"], "H1", ["H1", "M1"]):
        with pytest.raises(ValueError):
            predictor.predict_batch([frame, frame], [xt, xt], [yt, yt], 2, timeframes=invalid)
    legacy, _ = tiny_pair()
    with pytest.raises(ValueError, match="Legacy model"):
        KronosPredictor(legacy, tokenizer, device="cpu").predict(frame, xt, yt, 2, timeframe="H1")


@pytest.mark.parametrize("names", [("H1", "MN1"), TIMEFRAME_NAMES])
def test_conditioned_export_and_strict_reload_preserve_selection_and_embedding(tmp_path, names):
    model, tokenizer = tiny_pair()
    model.configure_timeframes(names)
    inject_adapters(model, {"adapter_rank": 2})
    assert model.timeframe_embedding.weight.requires_grad
    assert all(name == "timeframe_embedding.weight" or name.endswith((".a", ".b"))
               for name, value in model.named_parameters() if value.requires_grad)
    with torch.no_grad():
        model.timeframe_embedding.weight[8].fill_(.5)
        for name, value in model.named_parameters():
            if name.endswith(".b"):
                value.fill_(.01)
    model.eval()
    path = tmp_path / "conditioned"
    export_inference(model, path)
    config = json.loads((path / "config.json").read_text())
    assert config["timeframes"] == list(names)
    adapter = load_file(path / "adapter.safetensors")
    torch.testing.assert_close(adapter["timeframe_embedding.weight"], model.timeframe_embedding.weight)
    loaded, lineage = load_local_checkpoint(path, kind="model")
    hub_loaded = Kronos.from_pretrained(path, local_files_only=True).eval()
    pre, post = torch.randint(0, 4, (2, 2, 4))
    stamps = conditioned_stamps(timestamp_features(2, 4), ["H1", "MN1"])
    with torch.no_grad():
        expected = model(pre, post, stamps, use_teacher_forcing=True, s1_targets=pre)
        for restored in (loaded, hub_loaded):
            assert restored.timeframes == names
            assert restored.conditioning_identity == model.conditioning_identity
            actual = restored(pre, post, stamps, use_teacher_forcing=True, s1_targets=pre)
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    assert lineage["config"]["timeframes"] == list(names)
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    with pytest.raises(ValueError, match="conditioned ONNX export is unsupported"):
        export_onnx_bundle(tmp_path / "tokenizer", path, tmp_path / "onnx")
    assert not (tmp_path / "onnx").exists()


def test_legacy_config_without_new_field_still_loads_strictly(tmp_path):
    model, _ = tiny_pair()
    model.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("timeframes", None)
    config_path.write_text(json.dumps(config))
    loaded, _ = load_local_checkpoint(tmp_path, kind="model")
    assert loaded.timeframes == ()
    assert set(loaded.state_dict()) == set(model.state_dict())
    assert_equal(loaded.state_dict(), model.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Optimizer execution requires real CUDA")
def test_shared_adapter_conditioning_trains_and_exact_resume_restores_it(tmp_path):
    source = tmp_path / "fit_identity.json"
    source.write_text('{"timeframes":["H1","MN1"]}')

    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = "fixed-condition-cohort"

        def __len__(self):
            return 4

    def session(resume=None, names=("H1", "MN1")):
        torch.manual_seed(35)
        model, _ = tiny_pair(device="cuda")
        model.configure_timeframes(names)
        inject_adapters(model, {"adapter_rank": 2})
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.01, total_steps=4)
        config = {"adapter_rank": 2, "checkpoint_interval": 1, "resume_from": str(resume) if resume else None}
        recovery = ExactResume(model, optimizer, scheduler, config, [Dataset()], tmp_path / "run", steps_per_epoch=2)
        return model, optimizer, scheduler, recovery

    def step(model, optimizer, scheduler):
        pre, post = torch.randint(0, 4, (2, 2, 4), device="cuda")
        stamps = conditioned_stamps(timestamp_features(2, 4).cuda(), ["H1", "MN1"])
        optimizer.zero_grad()
        outputs = model(pre, post, stamps, use_teacher_forcing=True, s1_targets=pre)
        model.head.compute_loss(*outputs, pre, post)[0].backward()
        assert model.timeframe_embedding.weight.grad[[4, 8]].abs().sum() > 0
        optimizer.step()
        scheduler.step()

    model, optimizer, scheduler, recovery = session()
    original = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    step(model, optimizer, scheduler)
    assert model.timeframe_embedding.weight[[4, 8]].abs().sum() > 0
    for name, value in model.named_parameters():
        if name in original:
            assert torch.equal(value, original[name])
    recovery.boundary(0, 1, 1, float("inf"))
    checkpoint = latest(recovery)
    saved_embedding = model.timeframe_embedding.weight.detach().clone()
    step(model, optimizer, scheduler)
    expected = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
    model, optimizer, scheduler, recovery = session(checkpoint)
    assert model.timeframe_embedding.weight.requires_grad
    assert torch.equal(model.timeframe_embedding.weight, saved_embedding)
    assert recovery.step == 1
    step(model, optimizer, scheduler)
    assert_equal(expected, (model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
    assert json.loads(architecture_identity(model)[0]["settings"]["conditioning_identity"])["timeframes"] == ["H1", "MN1"]
    with pytest.raises(ValueError, match="identity"):
        session(checkpoint, names=("M1", "MN1"))
