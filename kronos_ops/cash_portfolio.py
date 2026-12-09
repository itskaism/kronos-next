"""Replay settled spot fills, not orders. Cash remains in its currency until explicitly converted."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Mapping

D = Decimal
ZERO = D(0)


def number(x, *, positive=False):
    if not isinstance(x, D) or not x.is_finite() or (positive and x <= 0):
        raise ValueError(
            "expected a finite Decimal" + (" greater than zero" if positive else "")
        )
    return x


@dataclass(frozen=True)
class Mark:
    price: Decimal
    observed: datetime
    available: datetime

    def at(self, t, max_age):
        if (
            self.observed.utcoffset() is None
            or self.available.utcoffset() is None
            or not self.observed <= self.available <= t
            or t - self.observed > max_age
        ):
            raise ValueError("unavailable, future or stale valuation mark")
        return number(self.price, positive=True)


@dataclass(frozen=True)
class Fill:
    id: str
    asset: str
    units: Decimal  # Positive purchase, negative sale.
    price: Decimal
    fee: Decimal  # In the asset's quote currency.


@dataclass(frozen=True)
class Conversion:
    id: str
    source: str
    debit: Decimal
    destination: str
    credit: Decimal  # Actual settled amount after FX costs; not a valuation rate.


@dataclass(frozen=True)
class Split:
    id: str
    asset: str
    ratio: Decimal  # New units per old unit; use unadjusted, post-event marks.


@dataclass(frozen=True)
class CashFlow:
    id: str
    currency: str
    kind: (
        str  # Actual settled entitlement, not an amount inferred from today's position.
    )
    amount: Decimal


@dataclass(frozen=True)
class Step:
    time: datetime
    prices: Mapping[str, Mark]
    fx_to_base: Mapping[str, Mark]
    events: tuple = ()  # Ordered fills/actions in the book at this instant, before valuation.


def replay_cash_portfolio(
    base, initial_cash, quote_currency, steps, *, max_age: timedelta
):
    """Value long-only, fully paid spot holdings. No implicit FX, margin, deposits or futures rolls."""
    if not isinstance(base, str) or not base or max_age < timedelta(0):
        raise ValueError("base currency and nonnegative max_age required")
    if any(
        not isinstance(a, str) or not a or not isinstance(c, str) or not c
        for a, c in quote_currency.items()
    ):
        raise ValueError("instrument and quote currency identifiers must be nonempty")
    start = number(initial_cash, positive=True)
    cash = {base: start}
    held = {}
    history = []
    seen = set()
    previous = None
    turnover = ZERO
    fees = ZERO
    peak = start
    worst = ZERO
    currencies = {base, *quote_currency.values()}
    for step in steps:
        t = step.time
        if t.utcoffset() is None or (previous is not None and t <= previous):
            raise ValueError(
                "valuation times must be timezone-aware and strictly increasing"
            )
        previous = t
        if base in step.fx_to_base:
            raise ValueError("base currency FX must not be overridden")

        def rate(currency):
            if currency == base:
                return D(1)
            if currency not in step.fx_to_base:
                raise ValueError(f"missing FX mark for {currency}")
            return step.fx_to_base[currency].at(t, max_age)

        def post(currency, delta):
            if currency not in currencies:
                raise ValueError(f"unknown currency {currency}")
            cash[currency] = cash.get(currency, ZERO) + delta
            if cash[currency] < 0:
                raise ValueError(f"insufficient settled cash: {currency}")

        for e in step.events:
            if not isinstance(e.id, str) or not e.id or e.id in seen:
                raise ValueError("duplicate or empty event ID")
            seen.add(e.id)
            if isinstance(e, (Split, Fill)) and e.asset not in quote_currency:
                raise ValueError("unknown instrument")
            if isinstance(e, Fill):
                units = number(e.units)
                price = number(e.price, positive=True)
                fee = number(e.fee)
                c = quote_currency[e.asset]
                if not units or fee < 0:
                    raise ValueError("zero quantity or negative fee")
                held[e.asset] = held.get(e.asset, ZERO) + units
                if held[e.asset] < 0:
                    raise ValueError("insufficient units; short position not supported")
                post(c, -units * price - fee)
                fx = rate(c)
                turnover += abs(units) * price * fx
                fees += fee * fx
            elif isinstance(e, Conversion):
                if e.source == e.destination:
                    raise ValueError("conversion requires different currencies")
                post(e.source, -number(e.debit, positive=True))
                post(e.destination, number(e.credit, positive=True))
            elif isinstance(e, Split):
                held[e.asset] = held.get(e.asset, ZERO) * number(e.ratio, positive=True)
            elif isinstance(e, CashFlow):
                amount = number(e.amount)
                if (
                    e.kind not in ("dividend", "interest", "withholding", "financing")
                    or (e.kind == "dividend" and amount < 0)
                    or (e.kind in ("withholding", "financing") and amount > 0)
                ):
                    raise ValueError("invalid settled cash-flow type or sign")
                post(e.currency, amount)
            else:
                raise ValueError("unsupported book event")
        exposure = {}
        for asset, units in held.items():
            if units:
                if asset not in step.prices:
                    raise ValueError(f"missing held asset mark for {asset}")
                exposure[asset] = (
                    units
                    * step.prices[asset].at(t, max_age)
                    * rate(quote_currency[asset])
                )
        equity = sum((v * rate(c) for c, v in cash.items() if v), ZERO) + sum(
            exposure.values(), ZERO
        )
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        worst = max(worst, dd)
        history.append(
            dict(
                time=t.isoformat(),
                cash=dict(cash),
                units=dict(held),
                exposure=exposure,
                equity=equity,
                drawdown=dd,
            )
        )
    if not history:
        raise ValueError("no valuation steps")
    return dict(
        base_currency=base,
        curve=history,
        initial_cash=start,
        net_change=history[-1]["equity"] - start,
        turnover=turnover,
        fill_fees=fees,
        max_drawdown=worst,
    )
