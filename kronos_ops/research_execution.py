"""Offline, single-position next-open research execution in native price units.

Required execution: quote_mode (constant_spread|observed_bid_ask),
source_quote_basis (mid|bid|ask), bar_interval_minutes; constant_spread also
requires spread in price units. Observed mode requires bid_/ask_ OHLC columns.
Optional slippage_bps, fee_bps, fee_per_unit default explicitly to zero.
Optional swap: timezone (IANA), time (HH:MM), long_per_unit/short_per_unit
(signed cash credits per underlying unit), triple_weekday (Monday=0), weekdays
(default Monday-Friday). Rates multiply units * contract_multiplier.

Required risk: initial_capital, risk_per_trade, max_gross_exposure (notional /
equity), max_drawdown and daily_loss_limit (positive fractions <=1).
Optional contract_multiplier (1), unit_step (.01), min_units (unit_step),
max_units, allow_short (True), daily_timezone (UTC). Units are underlying
quantity; capital and P&L must share the quote currency (no implicit FX).

Zero targets flatten next open, except reason=no_forecast, which holds an
existing position through sparse forecast tails. Decisions never fill at the
same close. Stops are entry-fill-relative executable bid (long) / ask (short)
levels. No pyramiding or live broker interface exists.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, time, timedelta
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .research_strategy import _integer, _number, _timestamps, _validate_frame


def _settings(execution, risk):
    if not isinstance(execution, dict) or not isinstance(risk, dict):
        raise ValueError("execution and risk must be mappings")
    required = {"quote_mode", "source_quote_basis", "bar_interval_minutes"}
    if not required.issubset(execution):
        raise ValueError(f"execution missing {sorted(required - set(execution))}")
    accepted = required | {"spread", "slippage_bps", "fee_bps", "fee_per_unit", "swap"}
    if set(execution) - accepted:
        raise ValueError(f"unknown execution settings: {sorted(set(execution) - accepted)}")
    e = dict(execution)
    if e["quote_mode"] not in {"constant_spread", "observed_bid_ask"} or e["source_quote_basis"] not in {"mid", "bid", "ask"}:
        raise ValueError("invalid quote_mode or source_quote_basis")
    e["bar_interval_minutes"] = _number(e["bar_interval_minutes"], "bar_interval_minutes", strict=True)
    for key in ("slippage_bps", "fee_bps", "fee_per_unit"):
        e[key] = _number(e.get(key, 0), key)
    if e["slippage_bps"] >= 10000:
        raise ValueError("slippage_bps must be less than 10000")
    if e["quote_mode"] == "constant_spread":
        if "spread" not in e:
            raise ValueError("constant_spread requires absolute spread")
        e["spread"] = _number(e["spread"], "spread")
    elif "spread" in e:
        raise ValueError("observed quotes must not also declare modeled spread")
    needed = {"initial_capital", "risk_per_trade", "max_gross_exposure", "max_drawdown", "daily_loss_limit"}
    if not needed.issubset(risk):
        raise ValueError(f"risk missing {sorted(needed - set(risk))}")
    accepted_risk = needed | {"contract_multiplier", "unit_step", "min_units", "max_units", "allow_short", "daily_timezone"}
    if set(risk) - accepted_risk:
        raise ValueError(f"unknown risk settings: {sorted(set(risk) - accepted_risk)}")
    r = dict(risk)
    for key in needed:
        r[key] = _number(r[key], key, strict=True)
    for key in ("risk_per_trade", "max_drawdown", "daily_loss_limit"):
        if r[key] > 1:
            raise ValueError(f"{key} cannot exceed 1")
    r["contract_multiplier"] = _number(r.get("contract_multiplier", 1), "contract_multiplier", strict=True)
    r["unit_step"] = _number(r.get("unit_step", .01), "unit_step", strict=True)
    r["min_units"] = _number(r.get("min_units", r["unit_step"]), "min_units", strict=True)
    if "max_units" in r:
        r["max_units"] = _number(r["max_units"], "max_units", strict=True)
        if r["max_units"] < r["min_units"]:
            raise ValueError("max_units cannot be less than min_units")
    if not isinstance(r.get("allow_short", True), bool):
        raise ValueError("allow_short must be boolean")
    r["allow_short"] = r.get("allow_short", True)
    r["daily_timezone"] = r.get("daily_timezone", "UTC")
    ZoneInfo(r["daily_timezone"])
    swap = e.get("swap")
    if swap is not None:
        required_swap = {"timezone", "time", "long_per_unit", "short_per_unit", "triple_weekday"}
        if not isinstance(swap, dict) or not required_swap.issubset(swap) or set(swap) - (required_swap | {"weekdays"}):
            raise ValueError("swap requires timezone,time,long_per_unit,short_per_unit,triple_weekday")
        swap = dict(swap)
        ZoneInfo(swap["timezone"])
        try:
            clock = datetime.strptime(swap["time"], "%H:%M")
        except (ValueError, TypeError) as exc:
            raise ValueError("swap time must be HH:MM") from exc
        if clock.strftime("%H:%M") != swap["time"]:
            raise ValueError("swap time must be HH:MM")
        for key in ("long_per_unit", "short_per_unit"):
            swap[key] = _number(swap[key], key, minimum=-math.inf)
        swap["triple_weekday"] = _integer(swap["triple_weekday"], "triple_weekday", 0)
        swap["weekdays"] = list(swap.get("weekdays", [0, 1, 2, 3, 4]))
        if swap["triple_weekday"] > 6 or not swap["weekdays"] or len(set(swap["weekdays"])) != len(swap["weekdays"]):
            raise ValueError("invalid swap weekdays")
        for weekday in swap["weekdays"]:
            if _integer(weekday, "swap weekday", 0) > 6:
                raise ValueError("invalid swap weekday")
        e["swap"] = swap
    return e, r


def _quotes(frame, execution):
    raw = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    basis = execution["source_quote_basis"]
    if execution["quote_mode"] == "constant_spread":
        spread = execution["spread"]
        bid = raw - (spread / 2 if basis == "mid" else spread if basis == "ask" else 0)
        ask = bid + spread
    else:
        names = [side + "_" + field for side in ("bid", "ask") for field in ("open", "high", "low", "close")]
        if not set(names).issubset(frame.columns):
            raise ValueError("observed_bid_ask requires complete bid/ask OHLC")
        bid = frame[names[:4]].to_numpy(dtype=float)
        ask = frame[names[4:]].to_numpy(dtype=float)
        if basis == "mid":
            midpoint = (bid + ask) / 2
            endpoints_match = np.allclose(raw[:, [0, 3]], midpoint[:, [0, 3]], rtol=1e-9, atol=1e-9)
            tolerance = 1e-9 + 1e-9 * np.maximum(np.abs(bid[:, 1:3]), np.abs(ask[:, 1:3]))
            extrema_bounded = ((raw[:, 1:3] >= bid[:, 1:3] - tolerance)
                               & (raw[:, 1:3] <= ask[:, 1:3] + tolerance)).all()
            # Side extrema need not occur together; their average is not a mid extremum.
            matches = endpoints_match and extrema_bounded
        else:
            matches = np.allclose(raw, bid if basis == "bid" else ask, rtol=1e-9, atol=1e-9)
        if not matches:
            raise ValueError("source OHLC does not match declared quote basis")
    for values in (bid, ask):
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("executable quotes must be positive finite prices")
        if len(values) and ((values[:, 1] < values.max(axis=1)).any() or (values[:, 2] > values.min(axis=1)).any()):
            raise ValueError("quote OHLC bounds are inconsistent")
    if (ask < bid).any():
        raise ValueError("crossed bid/ask quotes")
    return bid, ask


def _rollover_events(start, end, swap):
    if swap is None or end <= start:
        return []
    zone = swap["timezone"]
    first = start.tz_convert(zone).date()
    last = end.tz_convert(zone).date()
    hour, minute = map(int, swap["time"].split(":"))
    events = []
    day = first
    while day <= last:
        if day.weekday() in swap["weekdays"]:
            # Explicit local calendar construction, never UTC + 24 hours across DST.
            local = pd.Timestamp(datetime.combine(day, time(hour, minute)))
            try:
                instant = local.tz_localize(zone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
            except Exception as exc:
                raise ValueError("rollover clock is ambiguous/nonexistent at DST transition") from exc
            if start < instant <= end:
                events.append((instant, 3 if day.weekday() == swap["triple_weekday"] else 1))
        day += timedelta(days=1)
    return events


def simulate_strategy(frame, decisions, execution, risk):
    """Return strict JSON ledger, equity, applied costs, limits and assumptions."""
    timestamps = _validate_frame(frame)
    e, r = _settings(execution, risk)
    required = {"timestamps", "target_position", "reason", "stop_distance", "take_profit_distance", "max_holding_bars"}
    if not isinstance(decisions, pd.DataFrame) or len(decisions) != len(frame) or not required.issubset(decisions.columns):
        raise ValueError("decisions must align one-to-one with frame and contain required fields")
    if not _timestamps(decisions["timestamps"], "decision timestamps").equals(timestamps):
        raise ValueError("decision timestamps do not match frame")
    decisions = decisions.reset_index(drop=True)
    for row in decisions.to_dict("records"):
        if isinstance(row["target_position"], bool) or row["target_position"] not in (-1, 0, 1):
            raise ValueError("target_position must be -1,0,1")
        if not isinstance(row["reason"], str) or not row["reason"]:
            raise ValueError("decision reason must be a nonempty string")
        for key in ("stop_distance", "take_profit_distance"):
            _number(row[key], key, strict=row["target_position"] != 0)
        _integer(row["max_holding_bars"], "max_holding_bars")
    bid, ask = _quotes(frame, e)
    interval = pd.Timedelta(minutes=e["bar_interval_minutes"])
    opens = timestamps - interval
    if len(frame) > 1 and (opens[1:] < timestamps[:-1]).any():
        raise ValueError("bars overlap declared interval")
    multiplier = r["contract_multiplier"]
    slip = e["slippage_bps"] / 10000
    fee_rate = e["fee_bps"] / 10000
    initial = r["initial_capital"]
    cash = initial
    peak = initial
    largest_drawdown = 0.0
    position = None
    halted = False
    daily_halted = False
    day = None
    daily_start = initial
    trades, equity_curve = [], []
    execution_counts = Counter()
    total_fees = total_swap = spread_cost = slippage_cost = 0.0

    def fee(price, units):
        return units * multiplier * (price * fee_rate + e["fee_per_unit"])

    def mark(price):
        return cash if position is None else cash + position["side"] * (price - position["entry_price"]) * position["units"] * multiplier

    def drawdown(equity):
        nonlocal peak, largest_drawdown
        peak = max(peak, equity)
        value = max(0.0, 1 - equity / peak)
        largest_drawdown = max(largest_drawdown, value)
        return value

    def swap_between(start, end):
        nonlocal cash, total_swap
        if position is None:
            return
        for instant, weight in _rollover_events(start, end, e.get("swap")):
            rate = e["swap"]["long_per_unit" if position["side"] > 0 else "short_per_unit"]
            amount = rate * weight * position["units"] * multiplier
            cash += amount
            total_swap += amount
            position["swap"] += amount
            position["rollovers"].append({"timestamp": instant.isoformat(), "days": weight, "amount": amount})

    def close_position(quote, mid, instant, index, reason):
        nonlocal cash, position, total_fees, spread_cost, slippage_cost
        side, units = position["side"], position["units"]
        price = quote * (1 - side * slip)
        exit_fee = fee(price, units)
        gross = side * (price - position["entry_price"]) * units * multiplier
        exit_spread = side * (mid - quote) * units * multiplier
        exit_slippage = abs(price - quote) * units * multiplier
        cash += gross - exit_fee
        total_fees += exit_fee
        spread_cost += exit_spread
        slippage_cost += exit_slippage
        record = dict(position)
        record.update({
            "exit_time": instant.isoformat(), "exit_price": price, "exit_mid": mid,
            "exit_reason": reason,
            "holding_bars": index - position["entry_index"] + int(instant > opens[index]),
            "gross_pnl": gross, "fees": position["entry_fee"] + exit_fee,
            "swap": position["swap"],
            "net_pnl": gross - position["entry_fee"] - exit_fee + position["swap"],
            "spread_cost": position["spread_cost"] + exit_spread,
            "slippage_cost": position["slippage_cost"] + exit_slippage,
        })
        record.pop("entry_index")
        trades.append(record)
        execution_counts[reason] += 1
        position = None
        drawdown(cash)

    def limits(equity):
        nonlocal halted, daily_halted
        if equity <= 0 or drawdown(equity) >= r["max_drawdown"] - 1e-12:
            halted = True
            return "drawdown_limit"
        if daily_start > 0 and equity <= daily_start * (1 - r["daily_loss_limit"]) + 1e-12:
            daily_halted = True
            return "daily_loss_limit"
        return None

    def exposure_exceeded(quote, equity):
        return position is not None and quote * position["units"] * multiplier > max(0.0, equity) * r["max_gross_exposure"] + 1e-9

    for i in range(len(frame)):
        instant, end = opens[i], timestamps[i]
        mid_open = float((bid[i, 0] + ask[i, 0]) / 2)
        if position is not None and i:
            swap_between(timestamps[i - 1], instant)
        open_quote = float(bid[i, 0] if position is not None and position["side"] > 0 else ask[i, 0])
        opening_equity = mark(open_quote)
        new_day = instant.tz_convert(r["daily_timezone"]).date()
        if new_day != day:
            day, daily_start, daily_halted = new_day, opening_equity, False
        limit_reason = limits(opening_equity)
        if limit_reason is None and exposure_exceeded(open_quote, opening_equity):
            limit_reason = "exposure_limit"
        protected_exit = False
        if position is not None:
            side = position["side"]
            if side * (open_quote - position["stop_price"]) <= 0:
                close_position(open_quote, mid_open, instant, i, "gap_stop")
            elif limit_reason:
                close_position(open_quote, mid_open, instant, i, limit_reason)
            elif side * (open_quote - position["take_profit_price"]) >= 0:
                close_position(open_quote, mid_open, instant, i, "gap_take_profit")
            protected_exit = position is None
        instruction = decisions.iloc[i - 1] if i else None
        if instruction is not None:
            desired = int(instruction["target_position"])
            holding_instruction = desired == 0 and instruction["reason"] == "no_forecast"
            if position is not None and not holding_instruction and desired != position["side"]:
                close_position(float(bid[i, 0] if position["side"] > 0 else ask[i, 0]), mid_open, instant, i, "signal_flat" if desired == 0 else "signal_reverse")
            limits(cash if position is None else mark(float(bid[i, 0] if position["side"] > 0 else ask[i, 0])))
            if desired and position is None and not protected_exit:
                if halted or daily_halted:
                    execution_counts["entry_blocked_drawdown" if halted else "entry_blocked_daily_loss"] += 1
                elif desired < 0 and not r["allow_short"]:
                    execution_counts["entry_blocked_short"] += 1
                else:
                    quote = float(ask[i, 0] if desired > 0 else bid[i, 0])
                    price = quote * (1 + desired * slip)
                    stop = price - desired * float(instruction["stop_distance"])
                    take = price + desired * float(instruction["take_profit_distance"])
                    if min(stop, take) <= 0:
                        raise ValueError("stop/take-profit would create nonpositive price")
                    stop_fill = stop * (1 - desired * slip)
                    immediate_exit = float(bid[i, 0] if desired > 0 else ask[i, 0]) * (1 - desired * slip)
                    protective_fill = min(stop_fill, immediate_exit) if desired > 0 else max(stop_fill, immediate_exit)
                    risk_per_unit = multiplier * (abs(price - protective_fill) + price * fee_rate + protective_fill * fee_rate + 2 * e["fee_per_unit"])
                    cash_per_unit = fee(price, 1)
                    # Exposure cap is applied against equity AFTER entry costs/spread.
                    entry_loss = multiplier * (abs(price - quote) + (ask[i, 0] - bid[i, 0])) + cash_per_unit
                    notional_price = max(price, float(ask[i, 0] if desired < 0 else bid[i, 0]))
                    cap = cash * r["max_gross_exposure"] / (notional_price * multiplier + r["max_gross_exposure"] * entry_loss)
                    units = min(cash * r["risk_per_trade"] / risk_per_unit, cap, r.get("max_units", math.inf))
                    if cash_per_unit:
                        units = min(units, cash / cash_per_unit)
                    units = math.floor(units / r["unit_step"] + 1e-12) * r["unit_step"]
                    if units < r["min_units"] or units <= 0:
                        execution_counts["entry_blocked_size"] += 1
                    else:
                        entry_fee = fee(price, units)
                        entry_spread = desired * (quote - mid_open) * units * multiplier
                        entry_slippage = abs(price - quote) * units * multiplier
                        cash -= entry_fee
                        total_fees += entry_fee
                        spread_cost += entry_spread
                        slippage_cost += entry_slippage
                        position = {"side": desired, "units": units, "decision_time": timestamps[i - 1].isoformat(), "entry_time": instant.isoformat(), "entry_index": i, "entry_price": price, "entry_mid": mid_open, "entry_fee": entry_fee, "stop_price": stop, "take_profit_price": take, "max_holding_bars": int(instruction["max_holding_bars"]), "entry_reason": instruction["reason"], "swap": 0.0, "rollovers": [], "spread_cost": entry_spread, "slippage_cost": entry_slippage}
                        execution_counts["entry"] += 1
        if position is not None:
            side = position["side"]
            quotes = bid[i] if side > 0 else ask[i]
            # Newly opened orders can already be beyond their stop due to spread.
            if side * (float(quotes[0]) - position["stop_price"]) <= 0:
                close_position(float(quotes[0]), mid_open, instant, i, "entry_spread_stop")
        if position is not None:
            side = position["side"]
            quotes = bid[i] if side > 0 else ask[i]
            swap_between(instant, end)
            # Stops/risk barriers are evaluated before any favorable excursion.
            units_value = position["units"] * multiplier
            risk_floor = max(peak * (1 - r["max_drawdown"]), daily_start * (1 - r["daily_loss_limit"]))
            # Solve liquidation-equity threshold including exit fee and slippage.
            numerator = risk_floor - cash + side * position["entry_price"] * units_value + position["units"] * multiplier * e["fee_per_unit"]
            denominator = units_value * (side - fee_rate) * (1 - side * slip)
            barrier = numerator / denominator if denominator else position["stop_price"]
            stop = max(position["stop_price"], barrier) if side > 0 else min(position["stop_price"], barrier)
            stop_reason = "stop_loss"
            if side * (stop - position["stop_price"]) > 1e-10:
                stop_reason = "drawdown_limit" if peak * (1 - r["max_drawdown"]) >= daily_start * (1 - r["daily_loss_limit"]) else "daily_loss_limit"
            adverse = float(quotes[2] if side > 0 else quotes[1])
            favorable = float(quotes[1] if side > 0 else quotes[2])
            spread = float(ask[i, 2 if side > 0 else 1] - bid[i, 2 if side > 0 else 1])
            if side * (adverse - stop) <= 0:
                # If a limit is already exceeded at open, never invent a better fill.
                fill = min(stop, float(quotes[0])) if side > 0 else max(stop, float(quotes[0]))
                close_position(fill, fill + side * spread / 2, end, i, stop_reason)
                if stop_reason == "drawdown_limit":
                    halted = True
                elif stop_reason == "daily_loss_limit":
                    daily_halted = True
            elif side * (favorable - position["take_profit_price"]) >= 0:
                fill = position["take_profit_price"]
                favorable_column = 1 if side > 0 else 2
                spread = float(ask[i, favorable_column] - bid[i, favorable_column])
                close_position(fill, fill + side * spread / 2, end, i, "take_profit")
            elif i - position["entry_index"] + 1 >= position["max_holding_bars"]:
                close_position(float(quotes[3]), float((bid[i, 3] + ask[i, 3]) / 2), end, i, "time_exit")
        close_quote = float(bid[i, 3] if position is not None and position["side"] > 0 else ask[i, 3])
        equity = mark(close_quote)
        limit_reason = limits(equity)
        if limit_reason is None and exposure_exceeded(close_quote, equity):
            limit_reason = "exposure_limit"
        if position is not None and limit_reason:
            close_position(close_quote, float((bid[i, 3] + ask[i, 3]) / 2), end, i, limit_reason)
        if position is not None and i == len(frame) - 1:
            close_position(close_quote, float((bid[i, 3] + ask[i, 3]) / 2), end, i, "final_liquidation")
        equity = mark(close_quote)
        equity_curve.append({"timestamp": end.isoformat(), "equity": equity, "cash": cash, "unrealized_pnl": equity - cash, "position": 0 if position is None else position["side"], "units": 0.0 if position is None else position["units"], "drawdown": drawdown(equity)})
    wins = sum(trade["net_pnl"] > 0 for trade in trades)
    gains = sum(max(0.0, trade["net_pnl"]) for trade in trades)
    losses = -sum(min(0.0, trade["net_pnl"]) for trade in trades)
    net_return = cash / initial - 1
    output = {
        "metrics": {
            "initial_capital": initial, "final_equity": cash,
            "net_pnl": cash - initial, "total_return": net_return,
            "max_drawdown": largest_drawdown, "trade_count": len(trades),
            "win_rate": wins / len(trades) if trades else None,
            "profit_factor": gains / losses if losses else None,
            "decision_participation": float((decisions["target_position"] != 0).mean()) if len(decisions) else 0.0,
            "total_fees": total_fees, "total_swap": total_swap,
            "spread_cost": spread_cost, "slippage_cost": slippage_cost,
        },
        "trades": trades, "equity_curve": equity_curve,
        "decision_counts": dict(Counter(decisions["reason"])),
        "execution_counts": dict(execution_counts),
        "assumptions": {
            "execution": e, "risk": r,
            "decision_timing": "close decision -> next observed bar open; no_forecast holds existing position",
            "same_bar_policy": "stop/risk barrier before take profit; no favorable intrabar peak credited",
            "gap_policy": "stop and limit gaps execute opening quote, not stale trigger; no same-open reentry after protective exit",
            "exposure_policy": "size against post-entry equity; recheck executable notional/equity at observed opens and closes, flatten breaches",
            "swap_timing": "calendar events in (entry/previous close, exit close]; unknown intrabar exit timestamp assigned bar close",
            "cost_accounting": "gross_pnl includes executable spread/slippage; net subtracts distinct fees and adds signed swap; spread/slippage breakdown must not be subtracted twice",
            "decision_participation": "fraction of supplied decisions with nonzero target",
            "profit_factor": "null without losing trades", "win_rate": "null without trades",
            "currency": "capital and quote currency identical; units times contract_multiplier",
        },
        "limitations": [
            "Offline bar simulation, not tick/order-book or live broker execution.",
            "Observed quote extrema need not be simultaneous; intrabar spread decomposition uses corresponding side extrema and is an attribution estimate, not an additional charge.",
            "Intrabar stops precede targets conservatively; exact execution and rollover ordering inside a candle are unobservable.",
            "Daily loss baseline resets at each observed bar open in daily_timezone; bars crossing midnight do not provide an exact midnight mark.",
            "Gross exposure is capped on entry and checked at observed opens/closes, not continuously between them.",
            "Gaps may exceed stop, drawdown, daily loss and capital budgets; no guaranteed stops or negative-balance protection.",
            "No market impact, partial fills, financing beyond declared swap, or currency conversion is assumed.",
            "No annualized return or Sharpe is inferred without a trading calendar.",
        ],
    }
    json.dumps(output, allow_nan=False)
    return output
