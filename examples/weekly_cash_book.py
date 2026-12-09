"""Registered L1: non-executable fixed-notional cash-book diagnostic on pinned P1 reference marks."""

import argparse
import json
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path

from examples.frozen_pilot import SOURCES, load_marks
from kronos_ops.cash_portfolio import Fill, Mark, Step, replay_cash_portfolio


def run(fx, oil):
    quotes = {}
    for k, path in [("eurusd", fx), ("brent", oil)]:
        series = load_marks(path, k).resample("W-FRI")
        closes = series.last().where(series.count() >= 2).dropna()
        quotes[k] = {day: D(str(price)) for day, price in closes.items()}
    common = sorted(set.intersection(*(set(q) for q in quotes.values())))
    results = {}
    for y in (2023, 2024, 2025):
        days = [d for d in common if d.year == y]
        if len(days) < 2:
            raise ValueError("insufficient common weeks")
        rows = {}
        for arm, bp in [
            ("no_trade", None),
            ("zero_fee", 0),
            ("10bp", 10),
            ("25bp", 25),
        ]:
            qty = {a: D(4000) / q[days[0]] for a, q in quotes.items()}
            steps = []
            for i, day in enumerate(days):
                t = day.tz_localize("UTC").to_pydatetime()
                marks = {a: Mark(q[day], t, t) for a, q in quotes.items()}
                fills = []
                if bp is not None and (i == 0 or i == len(days) - 1):
                    for a, n in qty.items():
                        price = marks[a].price
                        fills.append(
                            Fill(
                                f"{i}-{a}",
                                a,
                                n if i == 0 else -n,
                                price,
                                n * price * D(bp) / 10000,
                            )
                        )
                steps.append(Step(t, marks, {}, tuple(fills)))
            book = replay_cash_portfolio(
                "USD",
                D(10000),
                dict.fromkeys(quotes, "USD"),
                steps,
                max_age=timedelta(0),
            )
            terminal = book["curve"][-1]
            assert not any(terminal["units"].values())
            rows[arm] = {
                **{
                    k: str(book[k])
                    for k in ("turnover", "fill_fees", "net_change", "max_drawdown")
                },
                "end_cash_usd": str(terminal["cash"]["USD"]),
            }
        results[y] = {
            "first_week": str(days[0].date()),
            "last_week": str(days[-1].date()),
            "weeks": len(days),
            "arms": rows,
        }
    return {
        "protocol": "L1-20263925",
        "source_sha256": {k: v[0] for k, v in SOURCES.items()},
        "years": results,
        "basis": "synthetic spot exposures, weekly reference closes, no executable quotes or historical delivery proof",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in SOURCES:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.eurusd, a.brent), indent=2, allow_nan=False))
