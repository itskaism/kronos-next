"""Deterministic, explicitly synthetic strategy controls (no model/market IO)."""
import numpy as np
import pandas as pd
import pytest

from kronos_ops.research_strategy import generate_decisions


def frame(prices=(100, 101, 102, 104, 105, 106)):
    prices = np.asarray(prices, dtype=float)
    return pd.DataFrame({"timestamps": pd.date_range("2026-01-05", periods=len(prices), freq="5min", tz="UTC"), "open": prices, "high": prices + .1, "low": prices - .1, "close": prices, "trend": np.ones(len(prices)), "context_ready": True, "event_blackout": False, "sessions": "london", "regime": "trend_up", "confirmation": 1, "confirmation_ready": True})


def forecasts(data, direction=1):
    rows = []
    for row in data.itertuples():
        mean = row.close + direction * 2
        rows.append({"origin": row.timestamps, "target": row.timestamps + pd.Timedelta(minutes=10), "mean_close": mean, "lower_close": mean - 1, "upper_close": mean + 1, "probability_up": .9 if direction > 0 else .1, "reference_close": row.close})
    return pd.DataFrame(rows)


def strategy(name="trend", **parameters):
    return {"name": name, "parameters": {"lookback": 2, "warmup_bars": 2, "stop_distance": 2, **parameters}}


@pytest.mark.parametrize("name", ["trend", "momentum", "breakout"])
def test_trend_momentum_breakout_and_warmup(name):
    data = frame()
    result = generate_decisions(data, forecasts(data), strategy(name), {})
    assert result.target_position.tolist() == [0, 0, 1, 1, 1, 1]
    assert result.reason[:2].tolist() == ["insufficient_history"] * 2
    assert result.stop_distance.tolist() == [2] * len(data)
    assert result.take_profit_distance.tolist() == [4] * len(data)


def test_mean_reversion_both_directions():
    for prices, direction in [((100, 102, 90), 1), ((100, 98, 110), -1)]:
        data = frame(prices)
        result = generate_decisions(data, forecasts(data, direction), strategy("mean_reversion"), {})
        assert result.target_position.iloc[-1] == direction


def test_short_trend_and_price_only_momentum():
    data = frame((106, 105, 103, 102))
    data["trend"] = -1
    assert generate_decisions(data, forecasts(data, -1), strategy(), {}).target_position.iloc[-1] == -1
    data["trend"] = 1
    assert generate_decisions(data, forecasts(data, -1), strategy(), {}).reason.iloc[-1] == "trend_filter"
    assert generate_decisions(data, forecasts(data, -1), strategy("momentum"), {}).target_position.iloc[-1] == -1


@pytest.mark.parametrize("column,value,parameters,reason", [
    ("context_ready", False, {}, "no_context"),
    ("event_blackout", True, {}, "event_blackout"),
    ("sessions", "asia", {"sessions": ["london"]}, "session_filter"),
    ("regime", "range", {"regimes": ["trend_up"]}, "regime_filter"),
    ("confirmation_ready", False, {"require_confirmation": True}, "confirmation_unavailable"),
    ("confirmation", -1, {"require_confirmation": True}, "confirmation_filter"),
    ("factor_rate", np.nan, {"factor_rules": [{"name": "rate"}]}, "factor_unavailable"),
    ("factor_rate", 3, {"factor_rules": [{"name": "rate", "max": 2}]}, "factor_filter"),
])
def test_explicit_context_filters(column, value, parameters, reason):
    data = frame()
    data[column] = value
    result = generate_decisions(data, forecasts(data), strategy(**parameters), {})
    assert result.reason.iloc[-1] == reason
    assert result.target_position.iloc[-1] == 0


def test_factor_availability_and_no_forecast_no_short():
    data = frame()
    data["factor_rate"] = 1.0
    data["factor_rate_available"] = False
    config = strategy(factor_rules=[{"name": "rate", "min": 0, "max": 2}])
    assert generate_decisions(data, forecasts(data), config, {}).reason.iloc[-1] == "factor_unavailable"
    result = generate_decisions(data, pd.DataFrame(), strategy(), {})
    assert result.reason.iloc[-1] == "no_forecast"
    assert not result.target_position.any()
    assert generate_decisions(data, forecasts(data), strategy("unknown"), {}).reason.eq("unknown_strategy").all()
    assert generate_decisions(data, forecasts(data), strategy("no_trade"), {}).reason.eq("no_trade_strategy").all()


def test_confidence_edge_and_short_disabled():
    data = frame()
    pred = forecasts(data)
    pred["probability_up"] = .5
    assert generate_decisions(data, pred, strategy(), {}).reason.iloc[-1] == "low_confidence"
    assert generate_decisions(data, forecasts(data), strategy(cost_threshold_bps=1000), {}).reason.iloc[-1] == "insufficient_edge"
    assert generate_decisions(data, forecasts(data, -1), strategy(), {"allow_short": False}).reason.iloc[-1] == "short_disabled"


def test_future_mutation_does_not_change_past_decisions():
    data = frame()
    original = generate_decisions(data, forecasts(data), strategy(), {})
    changed = data.copy()
    changed.loc[4:, ["open", "high", "low", "close"]] *= 2
    revised = generate_decisions(changed, forecasts(changed), strategy(), {})
    pd.testing.assert_frame_equal(original.iloc[:4], revised.iloc[:4])


@pytest.mark.parametrize("column,value,parameters", [
    ("event_blackout", True, {}),
    ("context_ready", False, {}),
    ("sessions", "asia", {"sessions": ["london"]}),
    ("regime", "range", {"regimes": ["trend_up"]}),
    ("confirmation_ready", False, {"require_confirmation": True}),
    ("factor_rate", 3.0, {"factor_rules": [{"name": "rate", "max": 2}]}),
])
def test_sparse_forecasts_do_not_disable_known_position_vetoes(column, value, parameters):
    from kronos_ops.experiment_matrix import _simulate
    data = frame((100, 101, 102, 103, 104, 105))
    data["factor_rate"] = 1.0
    predicted = forecasts(data).iloc[[2]]
    chosen = strategy(stop_distance=20, max_holding_bars=100, **parameters)
    config = {"data": {"contract": {"quote_convention": "mid"}},
              "execution": {"quote_mode": "constant_spread", "source_quote_basis": "mid", "spread": 0},
              "risk": {"initial_capital": 10000, "risk_per_trade": .1, "max_gross_exposure": 1,
                       "max_drawdown": .5, "daily_loss_limit": .5, "max_units": 1, "unit_step": 1}}
    control = _simulate(data, predicted, list(range(2, 6)), chosen, config, "M5")
    assert control["trades"][0]["exit_reason"] == "final_liquidation"
    assert control["trades"][0]["net_pnl"] == 2
    data.loc[3, column] = value
    vetoed = _simulate(data, predicted, list(range(2, 6)), chosen, config, "M5")
    assert vetoed["trades"][0]["exit_reason"] == "signal_flat"
    assert vetoed["trades"][0]["net_pnl"] == 1


@pytest.mark.parametrize("field,value", [("reference_close", 1), ("probability_up", 2), ("mean_close", float("inf")), ("lower_close", -1)])
def test_reject_invalid_forecast_units(field, value):
    data = frame()
    pred = forecasts(data)
    pred.loc[0, field] = value
    with pytest.raises(ValueError):
        generate_decisions(data, pred, strategy(), {})


def test_duplicate_or_naive_forecasts_and_bad_parameters_rejected():
    data = frame()
    pred = forecasts(data)
    with pytest.raises(ValueError):
        generate_decisions(data, pd.concat([pred, pred.iloc[:1]]), strategy(), {})
    pred["origin"] = pred.origin.dt.tz_localize(None)
    with pytest.raises(ValueError):
        generate_decisions(data, pred, strategy(), {})
    for parameters in ({"lookback": 1}, {"stop_distance": 0}, {"min_confidence": 1.1}, {"unknown": 1}):
        with pytest.raises(ValueError):
            generate_decisions(data, forecasts(data), strategy(**parameters), {})


def test_empty_frame_preserves_output_schema():
    data = frame().iloc[:0].reset_index(drop=True)
    result = generate_decisions(data, pd.DataFrame(), strategy(), {})
    assert list(result) == ["timestamps", "target_position", "reason", "stop_distance", "take_profit_distance", "max_holding_bars"]
    assert result.empty


def test_skewed_distribution_mean_may_be_outside_central_interval():
    data = frame()
    pred = forecasts(data)
    pred["upper_close"] = pred["reference_close"] + .5
    pred["lower_close"] = pred["reference_close"] - .5
    result = generate_decisions(data, pred, strategy(), {})
    assert result.target_position.iloc[-1] == 1


@pytest.mark.parametrize("name", ["trend", "momentum", "breakout", "mean_reversion"])
def test_bounded_history_preserves_full_history_signals_and_fills(name):
    from kronos_ops.experiment_matrix import _simulate
    from kronos_ops.research_execution import simulate_strategy
    data = frame(100 + .04 * np.arange(80) + np.sin(np.arange(80) / 2))
    predicted = forecasts(data).iloc[50:70]
    chosen = strategy(name, lookback=4, warmup_bars=7, max_holding_bars=3)
    config = {"data": {"contract": {"quote_convention": "mid"}},
              "execution": {"quote_mode": "constant_spread", "source_quote_basis": "mid", "spread": .1},
              "risk": {"initial_capital": 10000, "risk_per_trade": .1, "max_gross_exposure": 1,
                       "max_drawdown": .5, "daily_loss_limit": .5, "max_units": 1, "unit_step": 1}}
    region = list(range(50, 70))
    full = generate_decisions(data, predicted, chosen, config["risk"])
    expected = simulate_strategy(data.iloc[region].reset_index(drop=True), full.iloc[region].reset_index(drop=True),
                                 {**config["execution"], "bar_interval_minutes": 5}, config["risk"])
    actual = _simulate(data, predicted, region, chosen, config, "M5")
    for key in ("metrics", "trades", "equity_curve", "decision_counts"):
        assert actual[key] == expected[key]
