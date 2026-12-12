"""Synthetic E4 replay, global family and fail-closed controls."""
from __future__ import annotations

from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from examples import e4_non_ohlc_study as cli
from kronos_ops.non_ohlc_alpha import _COMPARATORS, evaluate_alpha_gate
from kronos_ops.non_ohlc_panel import CUTOFF_DATE, CUTOFF_EPOCH, load_non_ohlc_panel
from kronos_ops.non_ohlc_risk import _FRONTIER, evaluate_risk_gate
from kronos_ops.non_ohlc_study import _joint_evidence, run_non_ohlc_study
from tests.test_non_ohlc_panel import _crypto, _csv, _gold


_RISK = {"fit": ("2022-01-01", "2022-06-30"), "neural_fit": ("2022-01-01", "2022-06-30"),
         "val": ("2022-07-01", "2022-08-31"), "pre_audit": ("2022-01-01", "2022-08-31"),
         "audit": ("2022-09-01", "2022-12-31")}
_LOAD = partial(load_non_ohlc_panel, crypto_instruments=("BTCUSDT",), gold_split_bounds=_RISK,
                crypto_split_bounds=_RISK, alpha_split_bounds={k: v for k, v in _RISK.items() if k != "neural_fit"},
                min_gold_audit_count=70, min_crypto_risk_audit_count=100)


def test_global_holm_vetoes_both_otherwise_passing_tracks():
    p = 0.0032
    interval = {"simultaneous_interval": [-0.2, -0.1]}
    test = {**interval, "sensitivity": {"22": interval, "66": interval}}
    scores = dict.fromkeys(_FRONTIER, {"qlike": 1.0})
    scores.update(ridge_cjq_micro={"qlike": 0.8}, ridge_cjq_micro_shuffled={"qlike": 1.1})
    domains = {d: {"means": scores, "primary_contrasts": dict.fromkeys(_FRONTIER, test),
                   "mcs": {"included": ["ridge_cjq_micro"]}} for d in ("gold", "crypto")}
    risk = evaluate_risk_gate({
        "domains": domains, "coverage_gate_passed": True, "leakage_checks_passed": True, "all_garch_converged": True,
        "primary_raw_pvalues": {(f"risk:{d}", c): p for d in domains for c in _FRONTIER},
    })
    alpha = {
        "coverage_gate_passed": True, "exact_mark_accounting": True, "leakage_checks_passed": True,
        "metrics": {"xsec_perp_ridge_non_ohlc": {
            "7": {"net_sharpe": 1.2, "avg_daily_turnover": 0.25, "beta_btc": 0.02},
            "10": {"mean_daily_net_return": 0.001}}},
        "contrasts": {c: {"mean_excess": 0.002, "bootstrap_interval": [0.001, 0.003]} for c in _COMPARATORS},
        "identity_shuffle_p": 0.01, "primary_raw_pvalues": {("alpha", c): p for c in _COMPARATORS},
    }
    alpha["gate"] = evaluate_alpha_gate(alpha)
    assert risk["primary_adjusted_pvalues"]["gold"]["cjq_ols_smear"] == pytest.approx(14 * p)
    assert alpha["gate"]["adjusted_pvalues"]["cash"] == pytest.approx(3 * p)
    result = _joint_evidence(risk, alpha)
    assert len(result["global_holm"]) == 17
    assert all(v["adjusted_p"] == pytest.approx(17 * p) for v in result["global_holm"].values())
    for track in ("risk", "alpha"):
        assert result[track]["standalone_decision"] == "PASS"
        assert result[track]["decision"] == "NO-GO"
    assert not result["risk"]["clauses"]["gold"]["simultaneous_ci_and_dm"]
    assert not result["alpha"]["clauses"]["excess_vs_cash"]
    with pytest.raises(ValueError, match="duplicate"):
        _joint_evidence(risk, {"primary_raw_pvalues": {("risk:gold", "cjq_ols_smear"): p}})


def _random_walk(bars, width, rng, prefix=""):
    volatility = np.exp(rng.normal(-7, 0.4, len(bars["close_at"]) // width))
    changes = rng.normal(size=(len(volatility), width)) * volatility[:, None]
    prices = 100 * np.exp(np.r_[0.0, changes.ravel().cumsum()])
    opening, close = prices[:-1], prices[1:]
    bars[prefix + "open"] = opening
    bars[prefix + "close"] = close
    bars[prefix + "high"] = np.maximum(opening, close) * 1.0001
    bars[prefix + "low"] = np.minimum(opening, close) * 0.9999


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("e4")
    (root / "crypto").mkdir()
    dates = np.arange("2021-12-01", "2023-01-01", dtype="datetime64[D]").astype("datetime64[s]").astype(np.int64)
    rng = np.random.default_rng(651)
    gold = _gold(dates)
    _random_walk(gold, 96, rng, "mid_")
    gold["bid_close"] = gold["mid_close"] - gold["spread_close"] / 2
    gold["ask_close"] = gold["mid_close"] + gold["spread_close"] / 2
    perp, spot, funding, metrics = _crypto(dates=dates)
    _random_walk(perp, 288, rng)
    for key in ("open", "high", "low", "close"):
        spot[key] = perp[key] * 0.999
    perp.update(mark_open=perp["open"], mark_close=perp["close"])
    manifest = {"cutoff_epoch": CUTOFF_EPOCH, "cutoff_date": CUTOFF_DATE, "files": {}}
    for key, data in (("xauusd_5m", gold), ("crypto/BTCUSDT_perp_5m", perp), ("crypto/BTCUSDT_spot_5m", spot),
                      ("crypto/BTCUSDT_funding", funding), ("crypto/BTCUSDT_metrics_daily", metrics)):
        raw = _csv(data)
        (root / (key + ".csv")).write_bytes(raw)
        manifest["files"][key] = {"csv_sha256": sha256(raw).hexdigest(), "rows": len(next(iter(data.values())))}
    raw = json.dumps(manifest).encode()
    (root / "manifest.json").write_bytes(raw)
    return root, sha256(raw).hexdigest()


@pytest.fixture
def replay(sources, monkeypatch, tmp_path):
    root, digest = sources
    monkeypatch.setattr(cli, "load_non_ohlc_panel", _LOAD)
    ledger = tmp_path / "ledger.npz"
    args = ["--data-dir", str(root), "--expected-manifest-sha256", digest, "--predictions-out", str(ledger),
            "--steps", "2", "--batch-size", "16", "--bootstrap-resamples", "59", "--mcs-resamples", "49",
            "--shuffle-permutations", "19"]
    return args, ledger


def test_offline_csv_replay_and_ledger(replay, sources, tmp_path, capsys):
    args, ledger = replay
    out = tmp_path / "report.json"
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        assert cli.main([*args, "--out", str(out)]) == 0
    finally:
        torch.set_num_threads(previous)
    report = json.loads(out.read_text())
    json.dumps(report, allow_nan=False)
    assert report["status"] == "COMPLETE" and report["leakage_checks_passed"] is True
    assert report["selection_claim"] is report["promotion_authorized"] is False
    assert report["manifest_sha256"] == sources[1]
    assert report["sources"]["crypto/BTCUSDT_metrics_daily"]["kept_rows"] == 396
    assert report["code_sha256"]["examples/e4_non_ohlc_study.py"] == sha256(Path(cli.__file__).read_bytes()).hexdigest()
    assert report["environment"]["torch_threads"] == 1 and "git_commit" in report
    captured = capsys.readouterr()
    assert not captured.out
    for track in ("risk", "alpha"):
        assert f"E4-{track.title()}: {report[track]['decision']}" in captured.err
    assert len(report["global_holm"]) == 17
    for key, trial in report["global_holm"].items():
        group, comp = key.split("|")
        if group == "alpha":
            adjusted = report["alpha"]["adjusted_pvalues"][comp]
        else:
            adjusted = report["risk"]["primary_adjusted_pvalues"][group.split(":")[1]][comp]
        assert trial["adjusted_p"] == adjusted
        assert trial["raw_p"] == report[group.split(":")[0]]["primary_raw_pvalues"][key]
    with np.load(ledger, allow_pickle=False) as arrays:
        for domain, data in report["risk"]["domains"].items():
            assert "forecasts" not in data
            prefix = f"risk/{domain}/"
            actual = arrays[prefix + "target_rv"]
            for name, metrics in data["means"].items():
                ratio = actual / arrays[prefix + "forecasts/" + name]
                assert np.mean(ratio - np.log(ratio) - 1) == pytest.approx(metrics["qlike"])
        assert "daily_returns" not in report["alpha"] and "target_weights" not in report["alpha"]
        days = arrays["alpha/dates"]
        np.testing.assert_array_equal(arrays["alpha/fill_at"], days + 600)
        for name, metrics in report["alpha"]["metrics"].items():
            net = arrays["alpha/returns/" + name]
            assert net.shape == days.shape and net.mean() == pytest.approx(metrics["7"]["mean_daily_net_return"])
        assert np.std(arrays["alpha/returns/btc_buy_hold"]) > 0
        np.testing.assert_array_equal(arrays["alpha/weights/equal_weight_long"], np.ones((len(days), 1)))
        np.testing.assert_array_equal(arrays["alpha/weights/xsec_perp_ridge_non_ohlc"], np.zeros((len(days), 1)))


def test_expired_budget_writes_only_incomplete_json(replay, capsys):
    args, ledger = replay
    assert cli.main([*args, "--max-seconds", "0"]) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["status"] == "INCOMPLETE" and "time budget" in report["reason"]
    assert not {"risk", "alpha", "global_holm"}.intersection(report)
    assert "E4-Risk: INCOMPLETE" in captured.err and "E4-Alpha: INCOMPLETE" in captured.err
    assert not ledger.exists()


def test_late_snapshot_vetoes_both_tracks_without_ledger(sources):
    panel = _LOAD(sources[0])
    panel["alpha"]["snapshot_at"][0, 0] += 1
    report, ledger = run_non_ohlc_study(panel)
    json.dumps(report, allow_nan=False)
    assert not ledger and not report["leakage_checks_passed"] and "snapshot" in report["leakage_error"]
    assert report["risk"]["decision"] == report["alpha"]["decision"] == "INCONCLUSIVE_CONTROL"
    assert report["global_holm"] == {}


@pytest.mark.parametrize("options", [{"device": "auto"}, {"steps": False}, {"batch_size": 0}, {"max_seconds": -1},
                                     {"max_seconds": np.inf}, {"bootstrap_resamples": 1}, {"mcs_resamples": 1},
                                     {"shuffle_permutations": 0}, {"seed": -1}])
def test_invalid_settings_are_rejected_before_fitting(options):
    with pytest.raises(ValueError):
        run_non_ohlc_study({}, **options)
