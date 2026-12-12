from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples import frozen_pilot
from examples import weekly_calibrated_intervals as wci
from kronos_ops.regime_reliability import (
    RegimeCalibration,
    evaluate_regime_calibrated_intervals,
    fit_regime_interval_calibration,
    paired_block_difference,
)


SHA = "a" * 64
SCOPE = "SYNTH:D1:return:90pct"
DAY = 86_400


def _synthetic_two_regime_fixture(
    *,
    n_train: int = 80,
    n_cal: int = 120,
    n_test: int = 120,
    block: int = 20,
    seed: int = 42,
) -> dict:
    """Build deterministic two-regime heteroskedastic series with under-covering raw intervals."""
    rng = np.random.default_rng(seed)
    # Leave a 1-session embargo between calibration and test so the last calibration
    # label_ready strictly precedes the first test origin.
    total = n_train + n_cal + 1 + n_test
    # Alternating low-vol (0) and high-vol (1) regimes in persistent blocks.
    true_state = np.array([(i // block) % 2 for i in range(total)], dtype=np.int64)
    sigma = np.where(true_state == 0, 0.008, 0.060)
    # Positive realized variance proxy separated by regime with multiplicative noise.
    session_var = (sigma**2) * np.exp(rng.normal(0.0, 0.15, size=total))

    session_close = np.arange(1, total + 1, dtype=np.int64) * DAY
    session_available = session_close + 60
    session_decision = session_close + 120

    train_cutoff = int(session_available[n_train - 1])
    # Calibration rows occupy [n_train, n_train + n_cal); last label ready defines calibration_cutoff.
    cal_slice = slice(n_train, n_train + n_cal)
    test_slice = slice(n_train + n_cal + 1, total)

    origin = session_decision.copy()
    label_end = origin + DAY
    label_ready = label_end + 60
    calibration_cutoff = int(label_ready[n_train + n_cal - 1])

    # Deliberately narrow raw intervals [-0.005, +0.005] that under-cover in both regimes,
    # especially severely in the high-volatility regime.
    actual = rng.normal(0.0, sigma)
    lower = np.full(total, -0.005, dtype=np.float64)
    upper = np.full(total, 0.005, dtype=np.float64)

    return {
        "session_close": session_close,
        "session_available": session_available,
        "session_decision": session_decision,
        "session_variance": session_var,
        "true_state": true_state,
        "train_cutoff": train_cutoff,
        "calibration_cutoff": calibration_cutoff,
        "cal_slice": cal_slice,
        "test_slice": test_slice,
        "lower": lower,
        "upper": upper,
        "actual": actual,
        "origin": origin,
        "label_end": label_end,
        "label_ready": label_ready,
        "score_as_of": int(label_ready[-1]),
    }


def _fit_from_fixture(fx: dict, **overrides) -> RegimeCalibration:
    cs = fx["cal_slice"]
    kwargs = dict(
        session_close_at=fx["session_close"],
        session_available_at=fx["session_available"],
        session_variance=fx["session_variance"],
        lower=fx["lower"][cs],
        upper=fx["upper"][cs],
        actual=fx["actual"][cs],
        origin=fx["origin"][cs],
        label_end=fx["label_end"][cs],
        label_ready=fx["label_ready"][cs],
        train_cutoff=fx["train_cutoff"],
        calibration_cutoff=fx["calibration_cutoff"],
        scope=SCOPE,
        model_sha=SHA,
        alpha=0.10,
        high_prob_threshold=0.5,
        min_regime_rows=10,
        session_decision_at=fx["session_decision"],
    )
    kwargs.update(overrides)
    return fit_regime_interval_calibration(**kwargs)


def _eval_from_fixture(cal: RegimeCalibration, fx: dict, **overrides) -> dict:
    post_train = fx["session_close"] > fx["train_cutoff"]
    ts = fx["test_slice"]
    kwargs = dict(
        calibration=cal,
        session_close_at=fx["session_close"][post_train],
        session_available_at=fx["session_available"][post_train],
        session_decision_at=fx["session_decision"][post_train],
        session_variance=fx["session_variance"][post_train],
        lower=fx["lower"][ts],
        upper=fx["upper"][ts],
        actual=fx["actual"][ts],
        origin=fx["origin"][ts],
        label_end=fx["label_end"][ts],
        label_ready=fx["label_ready"][ts],
        scope=SCOPE,
        model_sha=SHA,
        score_as_of=fx["score_as_of"],
        block_length=8,
        bootstrap_draws=200,
        seed=7,
    )
    kwargs.update(overrides)
    return evaluate_regime_calibrated_intervals(**kwargs)


def test_two_regime_heteroskedastic_positive_control():
    fx = _synthetic_two_regime_fixture()
    cal = _fit_from_fixture(fx)
    assert isinstance(cal, RegimeCalibration)
    assert cal.regime_fallback_to_global == (False, False)
    assert sum(cal.calibration_regime_counts) == 120
    assert cal.regime_expansions[1].expansion > cal.regime_expansions[0].expansion
    assert cal.regime_expansions[0].expansion < cal.global_expansion.expansion < cal.regime_expansions[1].expansion

    res = _eval_from_fixture(cal, fx)
    assert res["selection_claim"] is False
    assert res["promotion_authorized"] is False
    assert res["cohort"]["planned"] == 120
    assert res["cohort"]["eligible"] == 120
    assert res["cohort"]["late"] == 0
    assert res["cohort"]["missing_actual"] == 0

    uncal = res["arms"]["uncalibrated"]["overall"]
    glob = res["arms"]["global_calibrated"]["overall"]
    reg = res["arms"]["regime_calibrated"]["overall"]

    # Raw intervals severely under-cover; both calibrated arms lift coverage toward 0.90.
    assert uncal["coverage"] < 0.45
    assert glob["coverage"] >= 0.80
    assert reg["coverage"] >= 0.80

    # Regime-conditioned expansion stays sharper in low-vol and wider in high-vol, improving interval score.
    reg_low = res["arms"]["regime_calibrated"]["by_regime"]["low"]
    reg_high = res["arms"]["regime_calibrated"]["by_regime"]["high"]
    assert reg_high["mean_width"] > reg_low["mean_width"]
    assert reg["interval_score"] < uncal["interval_score"]
    assert reg["interval_score"] < glob["interval_score"]

    # Paired moving-block bootstrap differences are populated and negative (lower loss is better).
    pd_diff = res["paired_differences"]
    assert pd_diff["available"] is True
    assert pd_diff["multiplicity_adjusted"] is False
    assert pd_diff["selection_claim"] is False
    assert pd_diff["regime_calibrated_minus_uncalibrated"]["difference_interval"][1] < 0.0
    assert pd_diff["regime_calibrated_minus_global_calibrated"]["difference_interval"][1] < 0.0
    assert pd_diff["global_calibrated_minus_uncalibrated"]["difference_vs_baseline"] < 0.0


def test_paired_block_difference_helper_exact_constant_shift():
    o = np.arange(1, 33, dtype=np.int64) * DAY
    e = o + DAY // 2
    base = np.linspace(0.1, 1.0, 32)
    diff = paired_block_difference(o, e, base - 0.25, base, block_length=4, bootstrap_draws=100, seed=11)
    assert diff["difference_vs_baseline"] == pytest.approx(-0.25)
    assert diff["difference_interval"] == pytest.approx([-0.25, -0.25])
    assert diff["multiplicity_adjusted"] is False
    assert diff["selection_claim"] is False


def test_strict_causality_future_and_late_mutations_do_not_leak():
    fx = _synthetic_two_regime_fixture(n_train=60, n_cal=60, n_test=40, block=15, seed=9)
    cal_orig = _fit_from_fixture(fx)
    eval_orig = _eval_from_fixture(cal_orig, fx)

    # 1. Mutating post-calibration session variances and test labels NEVER changes RegimeCalibration.
    fx_future = dict(fx)
    sv_mut = fx["session_variance"].copy()
    sv_mut[fx["session_decision"] > fx["calibration_cutoff"]] *= 50.0
    y_mut = fx["actual"].copy()
    y_mut[fx["test_slice"]] = 9.0
    fx_future["session_variance"] = sv_mut
    fx_future["actual"] = y_mut
    cal_future = _fit_from_fixture(fx_future)
    assert cal_future == cal_orig

    # 2. Mutating test session variances and test labels from test index k=20 onward NEVER changes
    #    any earlier test origin's causal posterior, regime, or calibrated interval.
    k = 20
    post_train = fx["session_close"] > fx["train_cutoff"]
    ts = fx["test_slice"]
    split_origin = fx["origin"][ts][k]

    sv_post = fx["session_variance"][post_train].copy()
    sc_post = fx["session_close"][post_train]
    sd_post = fx["session_decision"][post_train]
    sa_post = fx["session_available"][post_train]
    sv_post[sd_post >= split_origin] *= 100.0
    y_test_mut = fx["actual"][ts].copy()
    y_test_mut[k:] = -5.0

    eval_mut = evaluate_regime_calibrated_intervals(
        cal_orig,
        sc_post,
        sa_post,
        sd_post,
        sv_post,
        fx["lower"][ts],
        fx["upper"][ts],
        y_test_mut,
        fx["origin"][ts],
        fx["label_end"][ts],
        fx["label_ready"][ts],
        scope=SCOPE,
        model_sha=SHA,
        score_as_of=fx["score_as_of"],
        block_length=8,
        bootstrap_draws=100,
        seed=7,
    )
    assert eval_mut["per_origin"][:k] == eval_orig["per_origin"][:k]

    # 3. Mutating a late-delivered session's variance (available_at > decision_at) NEVER changes
    #    that origin's or any subsequent origin's regime posterior!
    sa_late = sa_post.copy()
    late_idx = len(sa_late) - 10
    sa_late[late_idx] = sd_post[late_idx] + 500
    sv_late_a = fx["session_variance"][post_train].copy()
    sv_late_b = sv_late_a.copy()
    sv_late_b[late_idx] *= 10_000.0

    res_a = evaluate_regime_calibrated_intervals(
        cal_orig, sc_post, sa_late, sd_post, sv_late_a,
        fx["lower"][ts], fx["upper"][ts], fx["actual"][ts],
        fx["origin"][ts], fx["label_end"][ts], fx["label_ready"][ts],
        scope=SCOPE, model_sha=SHA, score_as_of=fx["score_as_of"],
        block_length=8, bootstrap_draws=50, seed=7,
    )
    res_b = evaluate_regime_calibrated_intervals(
        cal_orig, sc_post, sa_late, sd_post, sv_late_b,
        fx["lower"][ts], fx["upper"][ts], fx["actual"][ts],
        fx["origin"][ts], fx["label_end"][ts], fx["label_ready"][ts],
        scope=SCOPE, model_sha=SHA, score_as_of=fx["score_as_of"],
        block_length=8, bootstrap_draws=50, seed=7,
    )
    assert res_a["per_origin"] == res_b["per_origin"]
    assert res_a["per_origin"][-10]["session_observed"] is False

    # 4. Late test labels (label_ready > score_as_of) and NaN actuals are explicitly counted and excluded.
    ts_y = fx["actual"][ts].copy()
    ts_y[2] = np.nan
    cutoff_score = int(fx["label_ready"][ts][-6])  # last 5 rows become late
    res_partial_1 = _eval_from_fixture(cal_orig, fx, actual=ts_y, score_as_of=cutoff_score)
    ts_y_mut_late = ts_y.copy()
    ts_y_mut_late[-5:] = 999.0
    res_partial_2 = _eval_from_fixture(cal_orig, fx, actual=ts_y_mut_late, score_as_of=cutoff_score)
    assert res_partial_1["cohort"]["planned"] == 40
    assert res_partial_1["cohort"]["late"] == 5
    assert res_partial_1["cohort"]["missing_actual"] == 1
    assert res_partial_1["cohort"]["eligible"] == 34
    assert res_partial_1["arms"] == res_partial_2["arms"]


def test_fallback_abstention_and_sparse_regime_fallback():
    fx = _synthetic_two_regime_fixture(n_train=60, n_cal=60, n_test=10, block=15, seed=5)
    cal = _fit_from_fixture(fx)
    n_test = 10

    # Construct explicit test controls:
    # - idx 0: data_ready=False -> abstain (required_data_unavailable)
    # - idx 1: candidate_eligible=False -> baseline fallback
    # - idx 2..4: candidate wider than max_width, baseline within max_width -> baseline fallback
    # - idx 5: both candidate and baseline wider than max_width -> abstain (no_eligible_interval)
    # - idx 6..9: both valid within max_width -> candidate
    data_ready = np.ones(n_test, dtype=bool)
    data_ready[0] = False
    candidate_eligible = np.ones(n_test, dtype=bool)
    candidate_eligible[1] = False

    # Make candidate intervals huge at idx 2..5 and tight at idx 6..9.
    lo = np.full(n_test, -0.001)
    hi = np.full(n_test, 0.001)
    lo[2:6] = -1.0
    hi[2:6] = 1.0

    b_lo = np.full(n_test, -0.02)
    b_hi = np.full(n_test, 0.02)
    b_lo[5] = -2.0
    b_hi[5] = 2.0

    # Pick max_width comfortably above tight regime-calibrated width + baseline width (0.04),
    # yet strictly below 2.0 (the inflated width at idx 2..5).
    max_width = 0.50
    res = _eval_from_fixture(
        cal,
        fx,
        lower=lo,
        upper=hi,
        baseline_lower=b_lo,
        baseline_upper=b_hi,
        data_ready=data_ready,
        candidate_eligible=candidate_eligible,
        max_width=max_width,
        block_length=8,
    )
    fb = res["arms"]["regime_with_fallback"]
    assert fb["baseline_source"] == "provided"
    assert fb["abstain_count"] == 2
    assert fb["baseline_count"] == 4
    assert fb["candidate_count"] == 4
    assert fb["active_count"] == 8
    assert fb["abstention_rate"] == pytest.approx(0.2)
    assert fb["fallback_rate"] == pytest.approx(0.4)
    assert fb["overall"]["rows"] == 8
    assert res["per_origin"][0]["fallback_source"] == "abstain"
    assert res["per_origin"][0]["fallback_reason"] == "required_data_unavailable"
    assert res["per_origin"][1]["fallback_source"] == "baseline"
    assert res["per_origin"][5]["fallback_source"] == "abstain"
    assert res["per_origin"][5]["fallback_reason"] == "no_eligible_interval"
    # Small n_test=10 < 2*8 cleanly marks paired_differences unavailable rather than crashing.
    assert res["paired_differences"]["available"] is False

    # All-abstain edge case returns None metrics cleanly.
    res_all_abstain = _eval_from_fixture(
        cal, fx, data_ready=np.zeros(n_test, dtype=bool), max_width=max_width
    )
    fb_empty = res_all_abstain["arms"]["regime_with_fallback"]
    assert fb_empty["active_count"] == 0
    assert fb_empty["abstention_rate"] == pytest.approx(1.0)
    assert fb_empty["overall"]["coverage"] is None

    # Sparse calibration regime triggers explicit fallback to global_expansion.
    cal_sparse = _fit_from_fixture(fx, min_regime_rows=55)
    assert cal_sparse.regime_fallback_to_global == (True, True)
    assert cal_sparse.regime_expansions[0] == cal_sparse.global_expansion
    assert cal_sparse.regime_expansions[1] == cal_sparse.global_expansion

    # Conformal rank impossibility (ceil((n+1)*(1-alpha)) > n) also falls back even when n >= min_regime_rows.
    cal_rank_fb = _fit_from_fixture(fx, alpha=0.02, min_regime_rows=5)
    assert cal_rank_fb.regime_fallback_to_global == (True, True)
    assert cal_rank_fb.regime_expansions[0] == cal_rank_fb.global_expansion
    assert cal_rank_fb.regime_expansions[1] == cal_rank_fb.global_expansion

    # Also test default baseline_source == "global_calibrated" when baseline_lower/upper omitted.
    res_default_base = _eval_from_fixture(cal, fx, max_width=10.0)
    assert res_default_base["arms"]["regime_with_fallback"]["baseline_source"] == "global_calibrated"

    # Default session_decision_at=None uses session_close_at cleanly in fit and eval.
    cal_default_dec = _fit_from_fixture(fx, session_decision_at=None, session_available_at=fx["session_close"])
    res_default_dec = _eval_from_fixture(
        cal_default_dec,
        fx,
        session_available_at=fx["session_close"][fx["session_close"] > fx["train_cutoff"]],
        session_decision_at=None,
    )
    assert res_default_dec["cohort"]["eligible"] == n_test


def test_validation_rejects_mismatched_identity_and_bad_clocks():
    fx = _synthetic_two_regime_fixture(n_train=60, n_cal=60, n_test=20, block=15, seed=3)
    cal = _fit_from_fixture(fx)
    ts = fx["test_slice"]

    # Mismatched model_sha
    with pytest.raises(ValueError, match="mismatch"):
        _eval_from_fixture(cal, fx, model_sha="b" * 64)

    # Mismatched scope
    with pytest.raises(ValueError, match="mismatch"):
        _eval_from_fixture(cal, fx, scope="OTHER:D1:return:90pct")

    # Test origin <= calibration_cutoff
    bad_origin = fx["origin"][ts].copy()
    bad_origin[0] = fx["calibration_cutoff"]
    with pytest.raises(ValueError, match="calibration_cutoff"):
        _eval_from_fixture(cal, fx, origin=bad_origin)

    # Non-monotonic test origin
    non_mono = fx["origin"][ts].copy()
    non_mono[2] = non_mono[1]
    with pytest.raises(ValueError, match="strictly increasing"):
        _eval_from_fixture(cal, fx, origin=non_mono)

    # label_ready < label_end
    bad_ready = fx["label_ready"][ts].copy()
    bad_ready[0] = fx["label_end"][ts][0] - 1
    with pytest.raises(ValueError, match="label_ready"):
        _eval_from_fixture(cal, fx, label_ready=bad_ready)

    # label_end <= origin
    bad_end = fx["label_end"][ts].copy()
    bad_end[0] = fx["origin"][ts][0]
    with pytest.raises(ValueError, match="label_end"):
        _eval_from_fixture(cal, fx, label_end=bad_end)

    # Non-monotonic session clocks during fit
    bad_sc = fx["session_close"].copy()
    bad_sc[5] = bad_sc[4]
    with pytest.raises(ValueError, match="session clocks"):
        _fit_from_fixture(fx, session_close_at=bad_sc)

    # Calibration origin preceding first causal post-train session
    early_origin = fx["origin"][fx["cal_slice"]].copy()
    early_origin[0] = fx["train_cutoff"] + 1  # strictly after train_cutoff, before first decision_at
    with pytest.raises(ValueError, match="precedes"):
        _fit_from_fixture(fx, origin=early_origin)

    # Invalid max_width, half-provided baseline, and block_length shorter than label overlap
    with pytest.raises(ValueError, match="max_width"):
        _eval_from_fixture(cal, fx, max_width=-1.0)
    with pytest.raises(ValueError, match="baseline_lower"):
        _eval_from_fixture(cal, fx, baseline_lower=fx["lower"][ts])
    with pytest.raises(ValueError, match="shorter than"):
        _eval_from_fixture(cal, fx, block_length=1)


def _synthetic_daily_marks(seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", "2025-12-31")
    # Regime shifts every ~65 business days (~1 quarter) so both regimes appear in train & calibration.
    regime = (np.arange(len(dates)) // 65) % 2
    daily_sigma = np.where(regime == 0, 0.0025, 0.014)
    rets = rng.normal(0.0, daily_sigma)
    prices = 100.0 * np.exp(np.cumsum(rets))
    return pd.Series(prices, index=dates)


def test_weekly_calibrated_intervals_study_and_cli_on_synthetic_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    fx_marks = _synthetic_daily_marks(seed=101)
    brent_marks = _synthetic_daily_marks(seed=202)

    # 1. Core study_marks works end-to-end on synthetic daily marks.
    result = wci.study_marks(fx_marks, "eurusd", bootstrap_draws=100)
    assert set(result["years"].keys()) == {"2023", "2024", "2025"}
    assert result["selection_claim"] is False
    assert result["promotion_authorized"] is False
    assert result["pooled"]["rows"] >= 150
    assert result["pooled"]["paired_differences"]["multiplicity_adjusted"] is False

    # Verify exact parity of uncalibrated intervals with D1's trailing 32-week [q05, q95].
    times, prices, _, ends = frozen_pilot.windows(fx_marks)
    closes = prices[:, 3]
    trailing = wci.distributions(closes, ends)["trailing"]
    q05, q95 = np.quantile(trailing, [0.05, 0.95], axis=1)
    first_2023 = result["years"]["2023"]["evaluation"]["per_origin"][0]
    match_idx = int(np.flatnonzero(wci._epoch_seconds(times)[ends] == first_2023["origin"])[0])
    assert first_2023["uncalibrated"] == pytest.approx([float(q05[match_idx]), float(q95[match_idx])])

    # 2. Unpatched study() refuses mismatched SHA-256 CSVs (fail closed!).
    bad_csv = tmp_path / "wrong.csv"
    bad_csv.write_text("Date,Country,Exchange rate\n2020-01-02,Euro,1.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        wci.study(bad_csv, "eurusd")

    # 3. CLI with --out and stdout using synthetic CSVs (SHA pin bypassed ONLY via monkeypatch).
    fx_csv = tmp_path / "fx.csv"
    brent_csv = tmp_path / "brent.csv"
    pd.DataFrame({"Date": fx_marks.index.strftime("%Y-%m-%d"), "Country": "Euro", "Exchange rate": fx_marks.values}).to_csv(
        fx_csv, index=False
    )
    pd.DataFrame({"Date": brent_marks.index.strftime("%Y-%m-%d"), "Price": brent_marks.values}).to_csv(
        brent_csv, index=False
    )
    patched_sources = {
        "eurusd": (frozen_pilot.digest(fx_csv), "Exchange rate"),
        "brent": (frozen_pilot.digest(brent_csv), "Price"),
    }
    monkeypatch.setattr(frozen_pilot, "SOURCES", patched_sources)
    monkeypatch.setattr(wci, "SOURCES", patched_sources)

    out_path = tmp_path / "r1_out.json"
    assert wci.main(["--eurusd", str(fx_csv), "--brent", str(brent_csv), "--out", str(out_path)]) == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["protocol"] == "R1-regime-calibrated-weekly-intervals"
    assert set(written["domains"].keys()) == {"eurusd", "brent"}
    assert written["promotion_authorized"] is False
    assert written["selection_claim"] is False

    # Existing --out refuses overwrite.
    with pytest.raises(SystemExit):
        wci.main(["--eurusd", str(fx_csv), "--brent", str(brent_csv), "--out", str(out_path)])

    # Omitting --out prints valid JSON to stdout.
    assert wci.main(["--eurusd", str(fx_csv), "--brent", str(brent_csv)]) == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["domains"]["eurusd"]["pooled"]["rows"] == written["domains"]["eurusd"]["pooled"]["rows"]
