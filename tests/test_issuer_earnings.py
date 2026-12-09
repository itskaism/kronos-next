import json
from datetime import datetime, timezone, date

import pytest

from examples.issuer_earnings import SNAPSHOT, asof, evaluate, extract_statement


def utc(day):
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


def test_corrected_snapshot_cannot_rewrite_earlier_actual_or_another_entity():
    row = {
        "entity": "A",
        "year": 2024,
        "quarter": 1,
        "publication_date": "2024-02-01",
        "retrieved_at": "2024-02-07T12:00:00+00:00",
        "value": 1,
    }
    revision = dict(row, retrieved_at="2024-03-01T08:00:00+00:00", value=2)
    rows = [revision, dict(row, entity="B", value=7), row]
    key = ("A", 2024, 1)
    assert asof(rows, utc("2024-02-02"), clock="release_plus_2d") == {}
    assert asof(rows, utc("2024-02-04"), clock="observed") == {}
    for clock, day in [("release_plus_2d", "2024-02-04"), ("observed", "2024-02-20")]:
        got = asof(rows, utc(day), clock=clock)
        assert got[key]["value"] == 1 and got[("B", 2024, 1)]["value"] == 7
    assert asof(rows, utc("2024-03-02"), clock="observed")[key]["value"] == 2


def test_pdf_current_quarter_not_comparative_annual_or_basic_eps():
    table = """Apple Inc. CONSOLIDATED STATEMENTS OF OPERATIONS (In millions)
    Three Months Ended       Twelve Months Ended
    September 28, September 30, September 28,
    2024 2023 2024
    Net sales: Total net sales (1) 94,930 89,498 391,035
    Earnings per share: Basic $ 1.99 $ 2.20\n Diluted $ 0.97 $ 1.46 $ 6.08\n Shares used"""
    revenue, eps = extract_statement(table, date(2024, 9, 28))
    assert revenue == 94930 and str(eps) == "0.97"
    with pytest.raises(ValueError, match="quarter differs"):
        extract_statement(table, date(2023, 9, 30))


def test_future_targets_and_current_quarter_revenue_are_not_forecast_inputs():
    data = json.loads(SNAPSHOT.read_text())["records"]
    before = evaluate(data)
    assert before["labels"] == 8 and before["observed_complete"] == 0
    changed = [
        dict(r, revenue_usd_millions=999999, diluted_gaap_eps_usd="12.34")
        if r["year"] == 2025 and r["quarter"] == 4
        else r
        for r in data
    ]
    after = evaluate(changed)
    assert before["rows"][:-1] == after["rows"][:-1]
    for name in ("seasonal", "scaled"):
        assert before["rows"][-1][name] == after["rows"][-1][name]
    assert before["modeled_mae_usd_per_share"] != after["modeled_mae_usd_per_share"]
