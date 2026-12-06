"""Hand-computed synthetic quote/capital controls; no market or broker access."""
import json

import pandas as pd
import pytest

from kronos_ops.research_execution import simulate_strategy, _rollover_events


def candles(rows, timestamps=None):
    data = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    data["timestamps"] = pd.date_range("2026-01-05T12:00Z", periods=len(data), freq="5min") if timestamps is None else pd.to_datetime(timestamps, utc=True)
    return data


def decisions(data, side=1, stop=20, take=40, holding=100):
    return pd.DataFrame({"timestamps": data.timestamps, "target_position": [side] + [0] * (len(data) - 1), "reason": ["test_entry"] + ["no_forecast"] * (len(data) - 1), "stop_distance": stop, "take_profit_distance": take, "max_holding_bars": holding})


def risk(**kwargs):
    return {"initial_capital": 10000, "risk_per_trade": .1, "max_gross_exposure": 1, "max_drawdown": .5, "daily_loss_limit": .5, "max_units": 1, "unit_step": 1, **kwargs}


def execution(**kwargs):
    return {"quote_mode": "constant_spread", "source_quote_basis": "mid", "bar_interval_minutes": 5, "spread": 0, **kwargs}


@pytest.mark.parametrize("side,end,expected", [(1, 110, 10), (-1, 90, 10), (1, 90, -10), (-1, 110, -10)])
def test_long_short_positive_and_negative_controls(side, end, expected):
    data = candles([(100, 100, 100, 100), (100, max(100, end), min(100, end), end)])
    result = simulate_strategy(data, decisions(data, side), execution(), risk())
    trade = result["trades"][0]
    assert trade["net_pnl"] == expected
    assert trade["exit_reason"] == "final_liquidation"
    assert result["metrics"]["final_equity"] == 10000 + expected
    assert result["equity_curve"][0]["position"] == 0
    assert result["equity_curve"][-1]["position"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("side,end,entry,exit_price,net", [
    (1, 110, 101.101, 108.891, 7.180008),
    (-1, 90, 98.901, 91.091, 7.220008),
])
def test_spread_slippage_fees_charged_once(side, end, entry, exit_price, net):
    data = candles([(100, 100, 100, 100), (100, max(100, end), min(100, end), end)])
    result = simulate_strategy(data, decisions(data, side), execution(spread=2, slippage_bps=10, fee_bps=10, fee_per_unit=.2), risk())
    trade = result["trades"][0]
    assert trade["entry_price"] == pytest.approx(entry)
    assert trade["exit_price"] == pytest.approx(exit_price)
    assert trade["net_pnl"] == pytest.approx(net)
    assert trade["spread_cost"] == pytest.approx(2)
    assert trade["slippage_cost"] == pytest.approx(.21 if side == 1 else .19)
    assert trade["fees"] == pytest.approx(.609992 if side == 1 else .589992)
    assert result["metrics"]["net_pnl"] == pytest.approx(net)


@pytest.mark.parametrize("basis", ["mid", "bid", "ask"])
def test_observed_quote_basis_is_not_silently_mid(basis):
    data = candles([(100, 100, 100, 100), (100, 110, 100, 110)])
    for field in ("open", "high", "low", "close"):
        mid = data[field].copy()
        data["bid_" + field] = mid - 1
        data["ask_" + field] = mid + 1
        data[field] = mid if basis == "mid" else data[basis + "_" + field]
    config = {"quote_mode": "observed_bid_ask", "source_quote_basis": basis, "bar_interval_minutes": 5}
    result = simulate_strategy(data, decisions(data), config, risk())
    assert result["trades"][0]["entry_price"] == 101
    assert result["trades"][0]["exit_price"] == 109
    assert result["metrics"]["net_pnl"] == 8
    data.loc[0, "ask_open"] = 98
    with pytest.raises(ValueError):
        simulate_strategy(data, decisions(data), config, risk())


def test_observed_mid_extrema_need_not_average_independent_side_extrema():
    data = candles([(101, 103.5, 99.5, 101)] * 2)
    for side, values in (("bid", (100, 102, 98, 100)), ("ask", (102, 106, 100, 102))):
        for field, value in zip(("open", "high", "low", "close"), values):
            data[side + "_" + field] = value
    config = {"quote_mode": "observed_bid_ask", "source_quote_basis": "mid", "bar_interval_minutes": 5}
    result = simulate_strategy(data, decisions(data), config, risk())
    assert result["trades"][0]["entry_price"] == 102
    assert result["trades"][0]["exit_price"] == 100
    assert result["metrics"]["net_pnl"] == -2
    for field in ("open", "close"):
        changed = data.copy()
        changed.loc[0, field] = 101.5
        with pytest.raises(ValueError, match="declared quote basis"):
            simulate_strategy(changed, decisions(changed), config, risk())


@pytest.mark.parametrize("side,opening,loss", [(1, 80, -20), (-1, 120, -20)])
def test_gap_stop_uses_open_not_old_stop(side, opening, loss):
    data = candles([(100, 100, 100, 100), (100, 101, 99, 100), (opening, opening + 1, opening - 1, opening)])
    result = simulate_strategy(data, decisions(data, side, stop=10, take=20), execution(), risk())
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["exit_reason"] == "gap_stop"
    assert trade["exit_price"] == opening
    assert trade["net_pnl"] == loss


@pytest.mark.parametrize("side", [1, -1])
def test_same_bar_stop_and_target_is_stop_first(side):
    data = candles([(100, 100, 100, 100), (100, 120, 80, 100)])
    result = simulate_strategy(data, decisions(data, side, stop=10, take=10), execution(), risk())
    assert result["trades"][0]["exit_reason"] == "stop_loss"
    assert result["metrics"]["net_pnl"] == -10


def test_next_open_delay_and_sparse_tail_holds_until_time_exit():
    data = candles([(50, 500, 1, 50), (100, 101, 99, 100), (110, 111, 109, 110), (120, 121, 119, 120)])
    result = simulate_strategy(data, decisions(data, stop=20, take=40, holding=2), execution(), risk())
    trade = result["trades"][0]
    assert trade["entry_price"] == 100
    assert trade["exit_price"] == 110
    assert trade["exit_reason"] == "time_exit"
    assert trade["holding_bars"] == 2
    assert result["equity_curve"][0]["units"] == 0


def test_explicit_zero_and_reversal_next_open():
    data = candles([(100, 100, 100, 100), (100, 102, 99, 101), (110, 111, 105, 106)])
    plan = decisions(data)
    plan.loc[1, "reason"] = "no_context"
    result = simulate_strategy(data, plan, execution(), risk())
    assert result["trades"][0]["exit_reason"] == "signal_flat"
    assert result["trades"][0]["exit_price"] == 110
    plan.loc[1, ["target_position", "reason"]] = [-1, "test_short"]
    result = simulate_strategy(data, plan, execution(), risk())
    assert [trade["side"] for trade in result["trades"]] == [1, -1]
    assert result["metrics"]["net_pnl"] == 14


def test_risk_exposure_and_minimum_size_limits():
    data = candles([(100, 100, 100, 100), (100, 101, 99, 100)])
    plan = decisions(data, stop=10)
    # $1000 * 1% / $10 = exactly one underlying unit.
    result = simulate_strategy(data, plan, execution(), risk(initial_capital=1000, risk_per_trade=.01, max_units=100))
    assert result["trades"][0]["units"] == 1
    # 0.05 * $1000 / $100 = 0.5 units, rounded down to 0.5 step.
    result = simulate_strategy(data, plan, execution(), risk(initial_capital=1000, max_gross_exposure=.05, max_units=100, unit_step=.1))
    assert result["trades"][0]["units"] == pytest.approx(.5)
    result = simulate_strategy(data, plan, execution(), risk(initial_capital=10, risk_per_trade=.001))
    assert result["trades"] == []
    assert result["execution_counts"]["entry_blocked_size"] == 1


@pytest.mark.parametrize("limit,reason", [("max_drawdown", "drawdown_limit"), ("daily_loss_limit", "daily_loss_limit")])
def test_intrabar_risk_limit_flattens_and_blocks_reentry(limit, reason):
    data = candles([(100, 100, 100, 100), (100, 101, 90, 95), (100, 101, 99, 100)])
    plan = decisions(data, stop=50, take=50)
    plan.loc[1, ["target_position", "reason"]] = [1, "test_entry"]
    result = simulate_strategy(data, plan, execution(), risk(initial_capital=100, max_gross_exposure=10, risk_per_trade=.5, **{limit: .05}))
    assert result["trades"][0]["exit_reason"] == reason
    assert result["metrics"]["net_pnl"] == pytest.approx(-5)
    assert len(result["trades"]) == 1
    assert result["execution_counts"]["entry_blocked_drawdown" if limit == "max_drawdown" else "entry_blocked_daily_loss"] == 1


def test_fees_included_in_stop_risk_sizing():
    data = candles([(100, 100, 100, 100), (100, 101, 80, 90)])
    result = simulate_strategy(data, decisions(data, stop=10), execution(fee_per_unit=1), risk(initial_capital=1200, risk_per_trade=.01, max_units=100))
    assert result["trades"][0]["units"] == 1
    assert result["metrics"]["net_pnl"] == -12


def swap(**kwargs):
    return {"timezone": "America/New_York", "time": "17:00", "long_per_unit": -1, "short_per_unit": .5, "triple_weekday": 2, **kwargs}


def test_rollover_calendar_obeys_dst_and_triple_day():
    events = _rollover_events(pd.Timestamp("2026-03-06T20:00Z"), pd.Timestamp("2026-03-11T22:00Z"), swap(weekdays=[0, 1, 2, 3, 4]))
    assert [(timestamp.isoformat(), days) for timestamp, days in events] == [
        ("2026-03-06T22:00:00+00:00", 1),
        ("2026-03-09T21:00:00+00:00", 1),
        ("2026-03-10T21:00:00+00:00", 1),
        ("2026-03-11T21:00:00+00:00", 3),
    ]


@pytest.mark.parametrize("side,amount", [(1, -3), (-1, 1.5)])
def test_triple_swap_is_charged_and_recorded(side, amount):
    data = candles([(100, 100, 100, 100)] * 3, ["2026-03-11T20:55Z", "2026-03-11T21:00Z", "2026-03-11T21:05Z"])
    result = simulate_strategy(data, decisions(data, side), execution(swap=swap()), risk())
    assert result["metrics"]["total_swap"] == amount
    assert result["metrics"]["net_pnl"] == amount
    assert result["trades"][0]["rollovers"] == [{"timestamp": "2026-03-11T21:00:00+00:00", "days": 3, "amount": amount}]


def test_weekend_gap_rollovers_and_ambiguous_clock_rejected():
    data = candles([(100, 100, 100, 100)] * 3, ["2026-03-06T21:50Z", "2026-03-06T21:55Z", "2026-03-09T21:05Z"])
    result = simulate_strategy(data, decisions(data), execution(swap=swap()), risk())
    assert result["metrics"]["total_swap"] == -2
    with pytest.raises(ValueError, match="ambiguous/nonexistent"):
        _rollover_events(pd.Timestamp("2026-11-01T00:00Z"), pd.Timestamp("2026-11-02T00:00Z"), swap(time="01:30", weekdays=[6]))


def test_no_signal_last_close_signal_and_empty_data_do_not_trade():
    data = candles([(100, 100, 100, 100)] * 2)
    plan = decisions(data)
    plan["target_position"] = [0, 1]
    result = simulate_strategy(data, plan, execution(), risk())
    assert result["trades"] == []
    assert result["metrics"]["win_rate"] is None
    assert result["metrics"]["profit_factor"] is None
    result = simulate_strategy(data.iloc[:0].reset_index(drop=True), plan.iloc[:0], execution(), risk())
    assert result["metrics"]["final_equity"] == 10000
    assert result["equity_curve"] == []
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("key,value", [("initial_capital", 0), ("risk_per_trade", 2), ("max_drawdown", -1), ("unit_step", 0), ("contract_multiplier", float("nan")), ("daily_loss_limit", True)])
def test_invalid_finance_risk_is_rejected(key, value):
    data = candles([(100, 100, 100, 100)] * 2)
    with pytest.raises(ValueError):
        simulate_strategy(data, decisions(data), execution(), risk(**{key: value}))


def test_invalid_prices_timing_and_costs_rejected():
    data = candles([(100, 100, 100, 100)] * 2)
    for kwargs in ({"spread": -1}, {"fee_bps": float("inf")}, {"slippage_bps": 10000}, {"source_quote_basis": "last"}, {"bar_interval_minutes": 10}):
        with pytest.raises(ValueError):
            simulate_strategy(data, decisions(data), execution(**kwargs), risk())
    plan = decisions(data)
    plan.loc[0, "stop_distance"] = 0
    with pytest.raises(ValueError):
        simulate_strategy(data, plan, execution(), risk())
    data.loc[0, "low"] = 0
    with pytest.raises(ValueError):
        simulate_strategy(data, decisions(data), execution(), risk())


def test_exposure_rechecked_after_price_change():
    data = candles([(100, 100, 100, 100), (100, 110, 100, 110), (110, 110, 110, 110)])
    result = simulate_strategy(
        data, decisions(data), execution(),
        risk(initial_capital=1000, max_gross_exposure=.05, max_units=100, unit_step=.1),
    )
    assert result["trades"][0]["units"] == pytest.approx(.5)
    assert result["trades"][0]["exit_reason"] == "exposure_limit"
    assert result["trades"][0]["net_pnl"] == 5


def test_gap_can_exceed_capital_without_fake_balance_floor():
    data = candles([(100, 100, 100, 100), (100, 100, 100, 100), (1, 1, 1, 1)])
    result = simulate_strategy(
        data, decisions(data, stop=10), execution(),
        risk(initial_capital=10, risk_per_trade=1, max_gross_exposure=100, max_drawdown=1, daily_loss_limit=1),
    )
    assert result["trades"][0]["exit_reason"] == "gap_stop"
    assert result["metrics"]["final_equity"] == -89
    assert result["metrics"]["max_drawdown"] == pytest.approx(9.9)
    json.dumps(result, allow_nan=False)
