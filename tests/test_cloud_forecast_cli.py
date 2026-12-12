from argparse import Namespace

import pandas as pd
import pytest

from kronos_next import forecast_cli as cli


def options(**values):
    return Namespace(**({"csv": None, "future": None, "freq": None, "steps": None} | values))


def test_calendar_preserves_session_gaps_and_absent_channels(tmp_path):
    bars = tmp_path / "hours.csv"
    bars.write_text("timestamps,open,high,low,close,volume\n2024-01-05T16:00:00-05:00,7,9,6,8,42\n")
    sessions = tmp_path / "sessions.csv"
    sessions.write_text("timestamps\n2024-01-08T09:00:00-05:00\n2024-01-09T09:00:00-05:00\n")
    data, history, future, columns = cli._inputs(options(csv=bars, future=sessions))
    assert history[0] == pd.Timestamp("2024-01-05T21:00:00Z")
    assert list(future) == [pd.Timestamp("2024-01-08T14:00:00Z"), pd.Timestamp("2024-01-09T14:00:00Z")]
    assert data.iloc[0]["amount"] == 0 and data.iloc[0]["volume"] == 42
    assert columns == ["open", "high", "low", "close", "volume"]
    with pytest.raises(ValueError, match="market calendar"):
        cli._inputs(options(csv=bars))


def test_fixed_interval_starts_after_history():
    _, history, future, columns = cli._inputs(options(freq="15min", steps=2))
    assert list(future - history[-1]) == [pd.Timedelta(minutes=15), pd.Timedelta(minutes=30)]
    assert columns == ["open", "high", "low", "close"]


@pytest.mark.parametrize(("values", "message"), [
    ({"freq": "0h"}, "positive fixed interval"), ({"steps": 513}, "between 1 and 512"),
    ({"steps": 0}, "between 1 and 512"),
])
def test_unusable_horizons_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        cli._inputs(options(**values))


@pytest.mark.parametrize(("rows", "message"), [
    ("2024-02-01", "naive timestamps"), ("2024-01-01T00:00Z", "after the history"),
    ("2024-02-01T00:00Z\n2024-02-01T00:00Z", "unique"), ("", "1 to 512"),
])
def test_invalid_calendar_never_reaches_forecasting(tmp_path, rows, message):
    schedule = tmp_path / "future.csv"
    schedule.write_text("timestamps\n" + rows + "\n")
    with pytest.raises(ValueError, match=message):
        cli._inputs(options(future=schedule))


def test_cpu_only_host_returns_no_forecast(monkeypatch, capsys):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as stopped:
        cli.main([])
    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "No NVIDIA GPU" in captured.err


def test_native_without_extension_stops_before_download(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli.torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setitem(sys.modules, "_kronos_native", None)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--backend", "native"])
    captured = capsys.readouterr()
    assert stopped.value.code == 1 and not captured.out and "kronos-next-native wheel" in captured.err


def test_amount_only_keeps_native_channel_order_without_inventing_output_volume(tmp_path):
    source = tmp_path / "amount.csv"
    source.write_text("timestamps,open,high,low,close,amount\n2024-01-01,1,2,1,2,170\n")
    bars, _, _, columns = cli._inputs(options(csv=source, freq="1h"))
    assert bars.iloc[0].tolist() == [1, 2, 1, 2, 0, 170]
    assert columns == ["open", "high", "low", "close", "amount"]


def test_explicit_cuda_device_fails_closed_without_cuda(monkeypatch, capsys):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--device", "cuda"])
    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "No NVIDIA GPU" in captured.err


@pytest.mark.parametrize(("argv", "message"), [
    (["--device", "cpu", "--samples", "0"], "--samples"),
    (["--device", "cpu", "--top-k", "-1"], "--top-k"),
    (["--device", "cpu", "--top-p", "0"], "--top-p"),
    (["--device", "cpu", "--top-p", "1.1"], "--top-p"),
    (["--device", "cpu", "--top-p", "nan"], "--top-p"),
    (["--device", "cpu", "--temperature", "0"], "--temperature"),
    (["--device", "cpu", "--temperature", "-0.5"], "--temperature"),
    (["--device", "cpu", "--temperature", "inf"], "--temperature"),
    (["--device", "cpu", "--seed", "-1"], "--seed"),
])
def test_sampling_flags_reject_invalid_values(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and message in captured.err


def test_torch_backend_cpu_forwards_sampling_and_cache_flags(monkeypatch, capsys):
    captured_calls = {}

    class StubPredictor:
        def __init__(self, model, tokenizer, *, device, max_context):
            captured_calls["init"] = {"model": model, "tokenizer": tokenizer, "device": device, "max_context": max_context}

        def predict(self, bars, history, future, pred_len, **kwargs):
            captured_calls["predict"] = {"pred_len": pred_len, **kwargs}
            return pd.DataFrame(
                [[1.0, 2.0, 0.5, 1.5, 0.0, 0.0]] * pred_len,
                index=future,
                columns=bars.columns,
            )

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.Kronos, "from_pretrained", lambda *_, **__: "stub-model")
    monkeypatch.setattr(cli.KronosTokenizer, "from_pretrained", lambda *_, **__: "stub-tok")
    monkeypatch.setattr(cli, "KronosPredictor", StubPredictor)

    rc = cli.main([
        "--backend", "torch", "--device", "cpu", "--steps", "2",
        "--samples", "3", "--top-k", "4", "--top-p", "0.8",
        "--temperature", "0.7", "--seed", "19", "--use-cache",
    ])
    assert rc == 0
    assert captured_calls["init"] == {
        "model": "stub-model", "tokenizer": "stub-tok", "device": "cpu", "max_context": 512,
    }
    assert captured_calls["predict"] == {
        "pred_len": 2, "T": 0.7, "top_k": 4, "top_p": 0.8,
        "sample_count": 3, "seed": 19, "use_cache": True, "verbose": False,
    }
    out = capsys.readouterr()
    assert "Kronos-small (torch) on cpu" in out.err
    assert len(out.out.strip().splitlines()) == 3


def test_native_backend_cpu_verifies_manifest_and_forwards_flags(monkeypatch, capsys):
    import sys
    import types
    import huggingface_hub
    from kronos_ops import native_engine

    expected = cli._expected_native_files()
    recorded = {}

    class StubNativeEngine:
        def __init__(self, model_dir, tokenizer_dir, *, device, max_context, evidence=False):
            recorded["init"] = {
                "model_dir": model_dir, "tokenizer_dir": tokenizer_dir,
                "device": device, "max_context": max_context, "evidence": evidence,
            }
            self.loaded_files = expected

        def forecast(self, request):
            recorded["request"] = request
            steps = len(request["series"][0]["future_timestamps"])
            return {"series": [{"mean": [[1.0, 2.0, 0.5, 1.5, 0.0, 0.0]] * steps}]}

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "_kronos_native", types.ModuleType("_kronos_native"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: f"/stub/{kw['repo_id']}")
    monkeypatch.setattr(native_engine, "NativeForecastEngine", StubNativeEngine)

    rc = cli.main([
        "--backend", "native", "--device", "cpu", "--steps", "2",
        "--samples", "3", "--top-k", "4", "--top-p", "0.8",
        "--temperature", "0.7", "--seed", "19", "--use-cache",
    ])
    assert rc == 0
    assert recorded["init"]["device"] == "cpu"
    assert recorded["init"]["max_context"] == 512
    assert recorded["init"]["evidence"] is True
    req = recorded["request"]
    assert req["schema_version"] == 1 and req["use_cache"] is True
    spec = req["series"][0]
    assert spec["sample_count"] == 3 and spec["seed"] == 19
    assert spec["sampling"] == {
        "temperature": 0.7, "top_k": 4, "top_p": 0.8, "generator": "torch_multinomial",
    }
    out = capsys.readouterr()
    assert "Kronos-small (native) on cpu" in out.err
    assert len(out.out.strip().splitlines()) == 3


def test_native_backend_rejects_manifest_hash_mismatch(monkeypatch, capsys):
    import copy
    import sys
    import types
    import huggingface_hub
    from kronos_ops import native_engine

    tampered = copy.deepcopy(cli._expected_native_files())
    tampered["model"]["model.safetensors"] = "0" * 64

    class TamperedNativeEngine:
        def __init__(self, model_dir, tokenizer_dir, *, device, max_context, evidence=False):
            assert evidence is True
            self.loaded_files = tampered

        def forecast(self, request):
            raise AssertionError("forecast must not execute when manifest hashes mismatch")

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "_kronos_native", types.ModuleType("_kronos_native"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: f"/stub/{kw['repo_id']}")
    monkeypatch.setattr(native_engine, "NativeForecastEngine", TamperedNativeEngine)

    with pytest.raises(ValueError, match="checkpoint-manifest.json"):
        cli.main(["--backend", "native", "--device", "cpu", "--steps", "2"])
    assert capsys.readouterr().out == ""
