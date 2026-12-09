from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import pytest

from kronos_ops.cash_portfolio import (
    CashFlow,
    Conversion,
    Fill,
    Mark,
    Split,
    Step,
    replay_cash_portfolio,
)

T = datetime(2024, 1, 2, tzinfo=timezone.utc)
U = T + timedelta(days=1)
CCY = {"A": "USD", "B": "EUR"}


def m(x, t):
    return Mark(D(x), t, t)


def book(*steps):
    return replay_cash_portfolio("USD", D(1000), CCY, steps, max_age=timedelta(0))


def test_two_assets_settled_cash_conversion_split_and_income_reconcile():
    s = Step(
        T,
        {"A": m(21, T), "B": m(11, T)},
        {"EUR": m("1.2", T)},
        (
            Conversion("ex", "USD", D(120), "EUR", D(100)),
            Fill("a", "A", D(10), D(20), D(2)),
            Fill("b", "B", D(5), D(10), D(1)),
        ),
    )
    e = Step(
        U,
        {},
        {"EUR": m("1.25", U)},
        (
            Split("split", "B", D(2)),
            CashFlow("div", "EUR", "dividend", D(3)),
            CashFlow("carry", "USD", "financing", D(-1)),
            Fill("sell-a", "A", D(-10), D(19), D(0)),
            Fill("sell-b", "B", D(-10), D(6), D(2)),
        ),
    )
    out = book(s, e)
    first, last = out["curve"]
    assert first["cash"] == {"USD": 678, "EUR": 49} and first["equity"] == D("1012.8")
    assert last["units"] == {"A": 0, "B": 0} and last["cash"] == {
        "USD": 867,
        "EUR": 110,
    }
    assert (
        out["turnover"] == 525
        and out["fill_fees"] == D("5.7")
        and out["net_change"] == D("4.5")
    )
    assert out["max_drawdown"] == D("8.3") / D("1012.8")
    changed = Step(U, {}, {"EUR": m(2, U)}, e.events)
    assert book(s, changed)["curve"][0] == first
    flat = book(Step(T, {}, {}), Step(U, {}, {}))
    assert flat["net_change"] == flat["turnover"] == flat["max_drawdown"] == 0


@pytest.mark.parametrize(
    "step,reason",
    [
        (Step(T, {}, {}, (Fill("b", "B", D(1), D(10), D(0)),)), "settled cash"),
        (Step(T, {}, {}, (Fill("a", "A", D(-1), D(10), D(0)),)), "insufficient units"),
        (Step(T, {}, {}, (Conversion("x", "USD", D(1), "EUR", D(1)),)), "missing FX"),
        (
            Step(
                T,
                {},
                {"EUR": Mark(D(1), T, U)},
                (Conversion("x", "USD", D(1), "EUR", D(1)),),
            ),
            "unavailable",
        ),
        (
            Step(U, {}, {"EUR": m(1, T)}, (Conversion("x", "USD", D(1), "EUR", D(1)),)),
            "stale",
        ),
        (Step(T, {}, {}, (Fill("a", "A", D(1), D(10), D(0)),)), "missing held asset"),
        (
            Step(
                T,
                {},
                {},
                (
                    CashFlow("x", "USD", "interest", D(1)),
                    CashFlow("x", "USD", "interest", D(1)),
                ),
            ),
            "duplicate",
        ),
    ],
)
def test_refuses_unfunded_or_unpriced_history(step, reason):
    with pytest.raises(ValueError, match=reason):
        book(step)
