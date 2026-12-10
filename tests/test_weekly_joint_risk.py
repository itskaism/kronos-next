import numpy as np
import pandas as pd

from examples.weekly_joint_risk import assess, weekly_returns


def test_target_and_future_returns_do_not_fit_their_own_scenario():
    rng = np.random.default_rng(17)
    idx = pd.date_range("2020-01-03", periods=160, freq="W-FRI")
    x = rng.normal(size=(160, 2))
    frame = pd.DataFrame(x, columns=["eurusd", "brent"], index=idx)
    original, _ = assess(frame, idx[-2:])
    altered = frame.copy()
    altered.iloc[-2:] += 10
    changed, _ = assess(altered, idx[-2:])
    a, b = original[0], changed[0]
    assert (a["scale"], a["seed"]) == (b["scale"], b["seed"])
    np.testing.assert_allclose(a["correlation"], b["correlation"], rtol=0, atol=1e-15)
    assert a["scores"]["shrunk"]["energy"] != b["scores"]["shrunk"]["energy"]
    altered = frame.copy()
    altered.iloc[-45, 0] = np.nan
    rows, missing = assess(altered, idx[-2:])
    assert not rows and missing == [str(d.date()) for d in idx[-2:]]


def test_single_quote_or_missing_week_never_bridges_returns():
    dates = pd.to_datetime(
        [
            "2024-01-04",
            "2024-01-05",
            "2024-01-12",
            "2024-01-18",
            "2024-01-19",
            "2024-01-25",
            "2024-01-26",
        ]
    )
    marks = pd.Series([10.0, 11.0, 99.0, 14.0, 16.0, 15.0, 13.0], index=dates)
    r = weekly_returns({"eurusd": marks, "brent": marks * 2})
    assert r.iloc[:3].isna().all().all()
    np.testing.assert_allclose(r.iloc[3], [np.log(13 / 16)] * 2)
