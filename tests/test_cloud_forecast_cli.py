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
