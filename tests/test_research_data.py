"""Synthetic consumer tests for source-bound point-in-time research frames."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from kronos_ops import research_data
from kronos_ops.config_hash import hash_mapping
from kronos_ops.research_data import prepare_research_data


@pytest.fixture
def contract():
    return {"instrument": "XAUUSD", "market_type": "cfd", "feed": "synthetic test feed",
            "quote_convention": "mid", "price_unit": "synthetic USD per ounce",
            "timezone": "UTC", "bar_timestamp": "close", "bar_interval": "5min",
            "volume": "absent", "amount": "absent", "missing_feature_encoding": "zero_sentinel",
            "source": "generated test fixture", "rights_reference": "author-owned synthetic fixture"}


def _bars(path, periods=48, start="2024-01-01T00:05:00Z", times=None, quotes=False):
    timestamps = pd.date_range(start, periods=periods, freq="5min") if times is None else times
    prices = 100 + np.arange(len(timestamps), dtype=float)
    frame = pd.DataFrame({"timestamps": timestamps, "open": prices, "high": prices + 2,
                          "low": prices - 1, "close": prices + 1})
    if quotes:
        for side, offset in (("bid", -.2), ("ask", .2)):
            for column in ("open", "high", "low", "close"):
                frame[f"{side}_{column}"] = frame[column] + offset
    frame.to_csv(path, index=False)
    return frame


def _prepare(path, contract, frames=("M5",), context=None, factors=None, as_of="2024-01-02T00:00:00Z"):
    return prepare_research_data(path, contract, list(frames), as_of=as_of,
                                 context={"rolling_window": 2, **(context or {})}, factor_sources=factors)


def _factor(path, rows, kind="numeric", name="rate", max_age=3600):
    pd.DataFrame(rows).to_csv(path, index=False)
    return {"path": str(path), "name": name, "kind": kind, "source": "synthetic releases",
            "rights_reference": "author-owned synthetic releases", "max_age_seconds": max_age}


def test_complete_closed_bins_preserve_ohlc_quotes_and_explicit_sentinels(tmp_path, contract):
    path = tmp_path / "prices.csv"
    original = _bars(path, periods=48, quotes=True)
    result = _prepare(path, contract, frames=("M5", "M15", "H1", "H4"))
    assert [len(result["frames"][key]) for key in ("M5", "M15", "H1", "H4")] == [48, 16, 4, 1]
    candle = result["frames"]["M15"].iloc[0]
    assert candle.timestamps == pd.Timestamp("2024-01-01T00:15Z")
    for prefix in ("", "bid_", "ask_"):
        assert candle[prefix + "open"] == original[prefix + "open"].iloc[0]
        assert candle[prefix + "high"] == original[prefix + "high"].iloc[:3].max()
        assert candle[prefix + "low"] == original[prefix + "low"].iloc[:3].min()
        assert candle[prefix + "close"] == original[prefix + "close"].iloc[2]
    for key, frame in result["frames"].items():
        assert isinstance(frame.index, pd.RangeIndex)
        assert str(frame.timestamps.dt.tz) == "UTC"
        assert frame[["volume", "amount"]].eq(0).all().all()
        assert frame.attrs["absent_features"] == ["volume", "amount"]
        assert frame.attrs["data_contract"] == result["contracts"][key]
        assert result["contracts"][key]["bar_timestamp"] == "close"
    assert result["manifest"]["source_contract"] == contract


def test_observed_tick_volume_and_amount_are_summed_not_fabricated(tmp_path, contract):
    path = tmp_path / "prices.csv"
    source = _bars(path, periods=3)
    source["volume"] = [1, 3, 7]
    source["amount"] = [11., 13., 17.]
    source.to_csv(path, index=False)
    declared = dict(contract, volume="tick_count", amount="observed_turnover", amount_unit="synthetic USD")
    frame = _prepare(path, declared, frames=("M15",))["frames"]["M15"]
    assert frame.volume.tolist() == [11.]
    assert frame.amount.tolist() == [41.]
    assert frame.attrs["absent_features"] == []


def test_open_timestamp_semantics_shift_before_aggregation_and_cutoff(tmp_path, contract):
    path = tmp_path / "opens.csv"
    source = _bars(path, periods=4, start="2024-01-01T00:00Z")
    result = _prepare(path, dict(contract, bar_timestamp="open"), frames=("M5", "M15"), as_of="2024-01-01T00:15Z")
    assert result["frames"]["M5"].timestamps.tolist() == list(pd.date_range("2024-01-01T00:05Z", periods=3, freq="5min"))
    aggregate = result["frames"]["M15"]
    assert len(aggregate) == 1
    assert aggregate.close.iloc[0] == source.close.iloc[2]
    assert result["manifest"]["source_bars_after_as_of"] == 1
    early = _prepare(path, dict(contract, bar_timestamp="open"), frames=("M15",), as_of="2024-01-01T00:14Z")
    assert early["frames"]["M15"].empty


def test_partial_first_last_internal_gap_and_empty_bins_are_not_filled(tmp_path, contract):
    path = tmp_path / "gaps.csv"
    source = _bars(path, periods=14)
    # Partial first, incomplete second, wholly missing third, complete fourth,
    # partial final bin: only 01:00 may survive.
    source = source.drop(index=[0, 4, 6, 7, 8])
    source.to_csv(path, index=False)
    result = _prepare(path, contract, frames=("M15",))
    frame = result["frames"]["M15"]
    assert frame.timestamps.tolist() == [pd.Timestamp("2024-01-01T01:00Z")]
    diagnostics = result["manifest"]["aggregation"]["M15"]
    assert diagnostics["dropped_bin_count"] == 4
    assert diagnostics["empty_bin_ranges"] == [{"first_close": "2024-01-01T00:45:00+00:00",
                                               "last_close": "2024-01-01T00:45:00+00:00",
                                               "count": 1, "reason": "missing_all_constituents"}]
    assert sorted(item["observed_bars"] for item in diagnostics["dropped_bins"]) == [2, 2, 2]


def test_never_upsamples_or_accepts_off_grid_source(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=3, times=pd.date_range("2024-01-01T00:15Z", periods=3, freq="15min"))
    with pytest.raises(ValueError, match="no upsampling"):
        _prepare(path, dict(contract, bar_interval="15min"), frames=("M5",))
    _bars(path, periods=3, start="2024-01-01T00:01Z")
    with pytest.raises(ValueError, match="align"):
        _prepare(path, contract)


def test_numeric_revisions_are_point_in_time_and_old_revision_does_not_replace_new_event(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=8)
    spec = _factor(tmp_path / "macro.csv", [
        {"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:10Z", "value": 1},
        {"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:25Z", "value": 2},
        {"event_time": "2024-01-01T00:15Z", "available_at": "2024-01-01T00:20Z", "value": 3},
        {"event_time": "2024-01-01T00:15Z", "available_at": "2024-01-01T00:35Z", "value": 4},
        {"event_time": "2024-01-01T01:00Z", "available_at": "2024-01-01T00:00Z", "value": 99},
    ])
    frame = _prepare(path, contract, factors=[spec], context={"required_factors": ["rate"]})["frames"]["M5"]
    assert np.isnan(frame.factor_rate.iloc[0])
    assert frame.factor_rate.iloc[1:].tolist() == [1., 1., 3., 3., 3., 4., 4.]
    assert not frame.context_ready.iloc[0]
    assert "missing_factor:rate" in frame.context_missing.iloc[0]
    assert frame.factor_rate_available_at.iloc[4] == pd.Timestamp("2024-01-01T00:20Z")
    assert frame.factor_rate_event_time.iloc[4] == pd.Timestamp("2024-01-01T00:15Z")


def test_stale_required_factor_does_not_become_fresh_from_revision(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=8)
    spec = _factor(tmp_path / "macro.csv", [
        {"event_time": "2024-01-01T00:05Z", "available_at": "2024-01-01T00:05Z", "value": 1},
        {"event_time": "2024-01-01T00:05Z", "available_at": "2024-01-01T00:20Z", "value": 2},
    ], max_age=600)
    frame = _prepare(path, contract, factors=[spec], context={"required_factors": ["rate"]})["frames"]["M5"]
    assert frame.context_ready.iloc[2]
    assert frame.factor_rate.iloc[2] == 1
    assert not frame.context_ready.iloc[3]
    assert np.isnan(frame.factor_rate.iloc[3])
    assert frame.factor_rate_stale.iloc[3] and not frame.factor_rate_missing.iloc[3]
    assert not frame.factor_rate_available.iloc[3]
    assert frame.factor_rate_age_seconds.iloc[3] == 900
    assert frame.context_missing.iloc[3] == "stale_factor:rate"


def test_absent_required_source_is_unknown_not_zero(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=4)
    frame = _prepare(path, contract, context={"required_factors": ["dollar"]})["frames"]["M5"]
    assert frame.factor_dollar.isna().all()
    assert frame.factor_dollar_missing.all()
    assert not frame.factor_dollar_available.any()
    assert not frame.context_ready.any()
    assert frame.context_missing.iloc[-1] == "missing_factor:dollar"


def test_event_blackout_uses_only_known_schedule_and_latest_known_revision(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=12)
    spec = _factor(tmp_path / "events.csv", [
        {"event_id": "release", "event_time": "2024-01-01T00:30Z", "available_at": "2024-01-01T00:20Z"},
        {"event_id": "release", "event_time": "2024-01-01T01:00Z", "available_at": "2024-01-01T00:25Z"},
        {"event_id": "unknown", "event_time": "2024-01-01T00:10Z", "available_at": "2024-01-02T00:00Z"},
    ], kind="events", name="calendar")
    context = {"event_blackout_minutes": {"before": 10, "after": 5}}
    frame = _prepare(path, contract, factors=[spec], context=context)["frames"]["M5"]
    assert frame.loc[frame.event_blackout, "timestamps"].tolist() == [
        pd.Timestamp("2024-01-01T00:20Z"), pd.Timestamp("2024-01-01T00:50Z"),
        pd.Timestamp("2024-01-01T00:55Z"), pd.Timestamp("2024-01-01T01:00Z")]


def test_higher_frame_confirmation_is_eligible_at_close_not_open(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=40)
    result = _prepare(path, contract, frames=("M5", "H1"), context={"confirmation": {"M5": "H1"}})
    frame = result["frames"]["M5"].set_index("timestamps")
    assert not frame.loc["2024-01-01T02:55Z", "confirmation_ready"]
    assert frame.loc["2024-01-01T02:55Z", "confirmation_timestamp"] == pd.Timestamp("2024-01-01T02:00Z")
    assert frame.loc["2024-01-01T03:00Z", "confirmation_ready"]
    assert frame.loc["2024-01-01T03:00Z", "confirmation"] == 1
    assert frame.loc["2024-01-01T03:00Z", "confirmation_timestamp"] == pd.Timestamp("2024-01-01T03:00Z")
    assert result["frames"]["H1"].confirmation_ready.all()
    stale = _prepare(path, contract, frames=("M5", "H1"), context={
        "confirmation": {"M5": "H1"}, "confirmation_max_age_seconds": {"M5": 300}})["frames"]["M5"].set_index("timestamps")
    assert stale.loc["2024-01-01T03:05Z", "confirmation_ready"]
    assert not stale.loc["2024-01-01T03:10Z", "confirmation_ready"]
    assert stale.loc["2024-01-01T03:10Z", "confirmation"] == 0


def test_context_and_confirmation_prefix_do_not_change_when_future_prices_change(tmp_path, contract):
    path = tmp_path / "prices.csv"
    source = _bars(path, periods=48)
    config = {"confirmation": {"M5": "H1"}}
    first = _prepare(path, contract, frames=("M5", "H1"), context=config)["frames"]["M5"]
    source.loc[36:, ["open", "high", "low", "close"]] *= 10
    source.to_csv(path, index=False)
    second = _prepare(path, contract, frames=("M5", "H1"), context=config)["frames"]["M5"]
    columns = ["trend", "volatility", "regime", "context_ready", "confirmation", "confirmation_ready", "confirmation_timestamp"]
    pd.testing.assert_frame_equal(first.loc[:35, columns], second.loc[:35, columns])


def test_dst_and_overnight_sessions_use_local_open_weekday(tmp_path, contract):
    path = tmp_path / "sessions.csv"
    times = pd.to_datetime(["2024-03-08T14:30Z", "2024-03-11T13:30Z",  # NY 09:30 across DST
                            "2024-11-01T22:00Z", "2024-11-02T01:00Z",  # Friday overnight
                            "2024-11-03T05:30Z", "2024-11-03T06:30Z",  # repeated NY 01:30
                            "2024-11-04T01:00Z"])
    _bars(path, times=times)
    sessions = [
        {"name": "ny", "timezone": "America/New_York", "open": "09:30", "close": "16:00", "weekdays": [0, 1, 2, 3, 4]},
        {"name": "overnight", "timezone": "UTC", "open": "22:00", "close": "06:00", "weekdays": [4]},
        {"name": "dst", "timezone": "America/New_York", "open": "01:00", "close": "02:00", "weekdays": [6]},
    ]
    frame = _prepare(path, contract, context={"sessions": sessions}, as_of="2024-11-05T00:00Z")["frames"]["M5"]
    assert frame.sessions.tolist() == ["ny", "ny", "overnight", "overnight", "dst", "dst", ""]


def test_source_hash_is_bound_to_the_same_bytes_that_were_parsed(tmp_path, contract, monkeypatch):
    path = tmp_path / "prices.csv"
    original = _bars(path, periods=3)
    payload = path.read_bytes()
    stable_reader = research_data.read_regular_bytes_nofollow
    calls = []

    def replace_after_snapshot(filename):
        calls.append(filename)
        snapshot = stable_reader(filename)
        changed = original.copy()
        changed[["open", "high", "low", "close"]] += 100
        changed.to_csv(path, index=False)
        return snapshot

    monkeypatch.setattr(research_data, "read_regular_bytes_nofollow", replace_after_snapshot)
    result = _prepare(path, contract)
    assert len(calls) == 1
    assert result["manifest"]["source"]["sha256"] == sha256(payload).hexdigest()
    assert result["frames"]["M5"].close.tolist() == original.close.tolist()
    assert result["manifest"]["source_contract_hash"] == hash_mapping(contract)
    manifest = dict(result["manifest"])
    digest = manifest.pop("manifest_hash")
    assert digest == hash_mapping(manifest)


def test_expected_source_hash_rejects_changed_price_or_factor_bytes(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=3)
    digest = sha256(path.read_bytes()).hexdigest()
    _prepare(path, dict(contract, expected_sha256=digest))
    with pytest.raises(ValueError, match="SHA-256"):
        _prepare(path, dict(contract, expected_sha256="0" * 64))
    spec = _factor(tmp_path / "macro.csv", [{"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:00Z", "value": 1}])
    spec["expected_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        _prepare(path, contract, factors=[spec])


@pytest.mark.parametrize("field", ["source", "rights_reference"])
def test_explicit_rights_and_provenance_required_for_every_source(tmp_path, contract, field):
    path = tmp_path / "prices.csv"
    _bars(path, periods=3)
    declared = dict(contract)
    declared.pop(field)
    with pytest.raises(ValueError, match=field):
        _prepare(path, declared)
    spec = _factor(tmp_path / "macro.csv", [{"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:00Z", "value": 1}])
    spec.pop(field)
    with pytest.raises(ValueError, match=field):
        _prepare(path, contract, factors=[spec])


def test_no_false_absent_channel_or_partial_observed_quote_support(tmp_path, contract):
    path = tmp_path / "prices.csv"
    source = _bars(path, periods=3)
    source["volume"] = 0
    source.to_csv(path, index=False)
    with pytest.raises(ValueError, match="declared absent"):
        _prepare(path, contract)
    source = source.drop(columns="volume")
    source["bid_open"] = source.open - .1
    source.to_csv(path, index=False)
    with pytest.raises(ValueError, match="eight"):
        _prepare(path, contract)


def test_delayed_ohlc_is_not_relabelled_as_known_at_close(tmp_path, contract):
    path = tmp_path / "prices.csv"
    source = _bars(path, periods=3)
    source["published"] = source.timestamps + pd.Timedelta(minutes=5)
    source.to_csv(path, index=False)
    with pytest.raises(ValueError, match="availability must equal"):
        _prepare(path, dict(contract, available_at_col="published"))


def test_ambiguous_naive_source_clock_and_naive_cutoff_fail(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, times=["2024-11-03 01:30:00"])
    # pandas' timezone exception type varies with its timezone backend.
    with pytest.raises(Exception, match="(?i)ambiguous|infer dst"):
        _prepare(path, dict(contract, timezone="America/New_York"), as_of="2024-11-04T00:00Z")
    _bars(path, periods=3)
    with pytest.raises(ValueError, match="timezone-aware"):
        _prepare(path, contract, as_of="2024-01-02 00:00")


def test_duplicate_macro_revision_identity_is_rejected(tmp_path, contract):
    path = tmp_path / "prices.csv"
    _bars(path, periods=3)
    spec = _factor(tmp_path / "macro.csv", [
        {"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:00Z", "value": 1},
        {"event_time": "2024-01-01T00:00Z", "available_at": "2024-01-01T00:00Z", "value": 2},
    ])
    with pytest.raises(ValueError, match="duplicate factor"):
        _prepare(path, contract, factors=[spec])


@pytest.mark.parametrize("names", [("rate", "rate_available"), ("rate_available", "rate")])
def test_factor_output_namespace_collision_rejected_in_both_source_orders(tmp_path, contract, names):
    path = tmp_path / "bars.csv"
    _bars(path)
    rows = {"event_time": ["2024-01-01T00:00Z"], "available_at": ["2024-01-01T00:00Z"], "value": [7.0]}
    sources = [_factor(tmp_path / f"{name}.csv", rows, name=name) for name in names]
    with pytest.raises(ValueError, match="collide"):
        _prepare(path, contract, factors=sources)
    safe = _factor(tmp_path / "other.csv", rows, name="other")
    good = _prepare(path, contract, factors=[sources[names.index("rate")], safe])["frames"]["M5"]
    assert good.factor_rate_available.dtype == bool
    assert good.factor_rate_available.iloc[0]
    with pytest.raises(ValueError, match="collide"):
        _prepare(path, contract, factors=[sources[names.index("rate")]],
                 context={"required_factors": ["rate_available"]})


def test_liquidity_context_uses_observed_spread_and_never_invents_missing_liquidity(tmp_path, contract):
    path = tmp_path / "bars.csv"
    _bars(path, periods=8, quotes=True)
    normal = _prepare(path, contract, context={"require_observed_liquidity": True,
                                             "liquidity_spread_threshold_bps": 50})["frames"]["M5"]
    assert normal.liquidity.eq("normal_spread").all()
    assert normal.observed_spread_bps.iloc[0] == pytest.approx(.4 / 101 * 10000)
    assert normal.context_ready.iloc[2:].all()
    wide = _prepare(path, contract, context={"require_observed_liquidity": True,
                                           "liquidity_spread_threshold_bps": 30})["frames"]["M5"]
    assert wide.liquidity.eq("wide_spread").all()
    assert not wide.context_ready.any()
    _bars(path, periods=8, quotes=False)
    unknown = _prepare(path, contract, context={"require_observed_liquidity": True})["frames"]["M5"]
    assert unknown.liquidity.eq("unknown").all()
    assert unknown.observed_spread_bps.isna().all()
    assert unknown.context_missing.str.contains("missing_liquidity").all()
    assert not unknown.context_ready.any()


def test_session_transition_cooldown_is_causal_and_explicit(tmp_path, contract):
    path = tmp_path / "bars.csv"
    _bars(path, periods=6)
    sessions = [{"name": "opening", "timezone": "UTC", "open": "00:00", "close": "00:15",
                 "weekdays": [0, 1, 2, 3, 4, 5, 6]}]
    context = {"sessions": sessions, "session_transition_cooldown_bars": 2}
    frame = _prepare(path, contract, context=context)["frames"]["M5"]
    assert frame.session_transition.tolist() == [False, False, True, False, False, False]
    assert frame.session_transition_blackout.tolist() == [False, False, True, True, False, False]
    assert frame.context_ready.tolist() == [False, False, False, False, True, True]
    control = _prepare(path, contract, context={"sessions": sessions})["frames"]["M5"]
    assert not control.session_transition_blackout.any()
    assert control.context_ready.iloc[2]
