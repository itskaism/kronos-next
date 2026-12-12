"""Offline E3 controls from synthetic five-minute prices through the forecast ledger."""
from __future__ import annotations

from hashlib import sha256
import json
import math

import numpy as np
import pytest
import torch

from examples.intraday_rv_scale_free import main
from kronos_ops.intraday_rv_baselines import compute_prequential_sf_har_anchors
from kronos_ops.intraday_rv_panel import (
    ALL_INSTRUMENTS, CUTOFF_DATE, CUTOFF_EPOCH, build_intraday_rv_panel, rescale_bars_log_space,
)
from kronos_ops.intraday_rv_study import (
    ARMS, AUDITS, AWARE, FROZEN, NATIVE, PRIMARY, PROFILE, SEEDS, SEQUENCE_ARMS, SHUFFLED, TABULAR,
    _arm_inputs, _fit_horizon, _leakage_checks, _schedule, _standardize, build_arm,
    evaluate_e3_sensitivities, shuffled_targets, verify_scale_equivariance,
)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _bars(seed, *, native=False):
    rng = np.random.default_rng(seed)
    dates = np.concatenate([np.busday_offset(f"{year}-01-01", np.arange(n), roll="forward")
                            for year, n in ((2013, 55), (2018, 63), (2019, 37), (2020, 73))])
    size = 288 if native else 96
    clock = dates.astype("datetime64[s]").astype(np.int64)[:, None] + (0 if native else 9 * 3600)
    times = clock + 300 * np.arange(1, size + 1)
    returns = rng.normal(size=times.shape) * rng.uniform(0.0001, 0.001, size=(len(dates), 1))
    close = 100 * np.exp(returns.cumsum(axis=1))
    opening = np.column_stack([np.full(len(dates), 100.), close[:, :-1]])
    high = np.maximum(opening, close) * np.exp(rng.uniform(0, 0.0002, times.shape))
    low = np.minimum(opening, close) * np.exp(-rng.uniform(0, 0.0002, times.shape))
    return {"close_at": times.ravel(), "open": opening.ravel(), "high": high.ravel(), "low": low.ravel(),
            "close": close.ravel(), "volume": np.ones(times.size)}


def _panel(sources):
    return build_intraday_rv_panel(sources, dev_instruments=tuple(sources), unseen_instruments=(),
                                    unseen_class_instruments=(), horizons=(1,))


def test_capacity_and_exact_masked_channels():
    models = {arm: build_arm(arm, seed=76) for arm in ARMS}
    counts = {arm: sum(p.numel() for p in model.parameters()) for arm, model in models.items()}
    assert {counts[a] for a in SEQUENCE_ARMS} == {counts[PRIMARY]}
    assert abs(counts[TABULAR] - counts[PRIMARY]) / counts[PRIMARY] <= 0.05
    assert {k for k, p in models[FROZEN].named_parameters() if p.requires_grad} == {"head.weight", "head.bias"}
    baseline = torch.tensor([[0.15], [1.7]])
    assert torch.equal(models[TABULAR](torch.randn(2, 18), baseline), baseline)
    panel = _panel({"EURUSD": _bars(79)})
    scalers = panel["scalers"]
    scalers["seq_scale_free"]["active_mask"][3] = False
    scalers["har_cjq_features"]["active_mask"][5] = False
    data = _standardize(panel["cohorts"][1]["val"], scalers, "cpu", torch.float64)
    assert not _arm_inputs(TABULAR, data)[0][:, 5].any()
    for arm in SEQUENCE_ARMS:
        values, mask = _arm_inputs(arm, data)
        expected = [True] * 9 + [arm == PROFILE] * 4 + [arm == AWARE]
        expected[3] = False
        assert torch.equal(mask, torch.tensor(expected).expand_as(values))
        assert not values[~mask].any()
        assert torch.equal(values[mask], data[0][mask])


def test_rescaled_bars_through_trained_arms_and_arithmetic_ensemble():
    sources = {"EURUSD": _bars(16), "USDJPY": _bars(74)}
    panel = _panel(sources)
    cohorts, scalers = panel["cohorts"][1], panel["scalers"]
    anchors, meta = compute_prequential_sf_har_anchors(cohorts)
    assert _leakage_checks(panel, cohorts, meta)
    meta["2018"]["max_label_end"] = int(np.datetime64("2018-01-01", "s").astype(np.int64))
    assert not _leakage_checks(panel, cohorts, meta)
    out = {"val": {}}
    diagnostics, models = _fit_horizon(cohorts, scalers, anchors, out, 1, "cpu", 3, 16, math.inf)
    assert diagnostics[FROZEN]["76"]["trainable_params"] == 33
    for arm in ARMS:
        np.testing.assert_array_equal(out["val"][arm], sum(out["val"][f"{arm}_seed{s}"] for s in SEEDS) / 3)
        assert not np.array_equal(out["val"][arm], anchors["val"])
    probe = verify_scale_equivariance(models, cohorts["val"], anchors["val"], scalers)
    assert probe["equivariance_checks_passed"] and probe["checks"]["mixed"][AWARE]["max_input_shift_error"] < 1e-6

    @torch.no_grad()
    def evaluate(split, b):
        data = _standardize(split, scalers, "cpu", torch.float64)
        forecasts = {}
        for arm in (PRIMARY, TABULAR, PROFILE):
            inputs = _arm_inputs(arm, data)
            seeds = [m.double()(*inputs, torch.from_numpy(b[:, None]))[:, 0].numpy() for m in models[arm].values()]
            forecasts[arm] = np.stack([*seeds, sum(seeds) / 3])
        values, observed = _arm_inputs(AWARE, data)
        assert observed[..., 13].all()
        return forecasts, values[..., 13].numpy() * scalers["seq_log_a22"]["std"]

    b = anchors["val"]
    before, original = evaluate(cohorts["val"], b)
    for c in (0.1, 10.0):
        scaled = _panel({s: rescale_bars_log_space(bars, c) for s, bars in sources.items()})["cohorts"][1]
        scaled_b = compute_prequential_sf_har_anchors(scaled)[0]["val"]
        np.testing.assert_allclose(scaled_b / b, c**2, rtol=1e-9)
        after, shifted = evaluate(scaled["val"], scaled_b)
        assert np.max(np.abs(shifted - original - 2 * np.log(c))) < 1e-6
        for arm, y in before.items():
            assert np.max(np.abs(np.log(after[arm] / scaled_b) - np.log(y / b))) < 1e-6
            assert np.max(np.abs(np.log(after[arm] / y) - 2 * np.log(c))) < 1e-6
    scalers["seq_log_a22"]["active_mask"][0] = False
    assert not verify_scale_equivariance(models, cohorts["val"], b, scalers)["equivariance_checks_passed"]


def test_shuffle_preserves_anchor_and_balancing_is_hierarchical():
    symbols = np.repeat(["a", "b", "c"], [7, 7, 3])
    dates = np.r_[np.arange(7), np.arange(7), [0, 3, 5]]
    anchor = np.exp(np.linspace(-15, 10, len(symbols)))
    ratio = dates + np.repeat([1, 11, 51], [7, 7, 3])
    train = {"instrument": symbols, "origin_date": dates, "asset_class": np.where(symbols == "c", "index", "fx"),
             "target_rv": anchor * ratio}
    shuffled = shuffled_targets(train, anchor, 651) / anchor
    for s in np.unique(symbols):
        np.testing.assert_allclose(np.sort(shuffled[symbols == s]), ratio[symbols == s])
    np.testing.assert_allclose(shuffled[:7] + 10, shuffled[7:14])
    assert not np.isclose(shuffled, ratio).any()
    schedule = _schedule(train, 76, 1, 192, 256)
    draws = symbols[schedule]
    np.testing.assert_allclose([(draws == s).mean() for s in "abc"], [.25, .25, .5], atol=.01)
    assert not np.array_equal(schedule, _schedule(train, 76, 5, 192, 256))


def test_noise_and_completeness_keep_original_frontier():
    split = {"instrument": np.repeat("a", 3), "asset_class": np.repeat("fx", 3), "origin_date": 86400 * np.arange(3),
             "target_rv": np.ones(3), "target_rv10": np.array([np.nan, 2., 2.]), "target_rv15": np.array([0., 3., 3.]),
             "a22": np.ones(3), "target_full": np.array([True, True, False]), "history_full": np.array([True, False, True])}
    forecasts = {PRIMARY: np.full(3, 2.), "winner": np.full(3, 1.1), "alternative": np.full(3, 2.1)}
    regimes = {PRIMARY: "neural", "winner": "zero_shot", "alternative": "adapted"}
    panels = {1: dict.fromkeys(AUDITS, split)}
    predictions = {1: dict.fromkeys(AUDITS, forecasts)}
    results = evaluate_e3_sensitivities({"cohorts": panels}, predictions, regimes)
    for scores in results["primary"].values():
        assert scores["best_realistic_benchmark"] == "winner"
        assert scores["target_rv10"]["ranking_reverses"]
        assert scores["target_rv10"]["median_rv5_ratio"] == .5
        assert scores["target_rv15"]["delta_vs_frontier"] < 0
        assert scores["target_full_96"]["retained_rows"] == 2
        assert scores["history_and_target_full_96"]["selection_rates"] == {"a": 1 / 3}


def _write_inputs(root):
    files = {}
    bars = _bars(64)
    for symbol in (*ALL_INSTRUMENTS, "BTCUSDT_native247"):
        native = symbol.endswith("_native247")
        source = _bars(781, native=True) if native else bars
        count = len(source["open"]) if symbol in ("EURUSD", "USDCAD", "BTCUSDT") or native else 96
        rows = zip(*(v[:count] for v in source.values()))
        payload = ("close_at,open,high,low,close,volume\n" + "".join(",".join(map(str, row)) + "\n" for row in rows)).encode()
        (root / f"{symbol}.csv").write_bytes(payload)
        files[symbol] = {"mode": "native_247" if native else "matched_core", "rows_5m": count,
                         "csv_sha256": sha256(payload).hexdigest()}
    manifest = json.dumps({"files": files, "cutoff_epoch": CUTOFF_EPOCH, "cutoff_date": CUTOFF_DATE}).encode()
    (root / "manifest.json").write_bytes(manifest)
    return sha256(manifest).hexdigest()


def test_offline_cli_outputs_real_ledger_and_refuses_expired_budget(tmp_path, capsys):
    digest = _write_inputs(tmp_path)
    path, ledger = tmp_path / "report.json", tmp_path / "predictions.npz"
    args = ["--data-dir", str(tmp_path), "--expected-manifest-sha256", digest, "--steps", "1", "--batch-size", "8",
            "--bootstrap-resamples", "16", "--mcs-resamples", "16"]
    assert main([*args, "--out", str(path), "--predictions-out", str(ledger)]) == 0
    report = json.loads(path.read_text())
    assert report["status"] == "COMPLETE" and report["manifest_sha256"] == digest
    assert report["equivariance_checks_passed"] and report["leakage_checks_passed"]
    assert report["selection_claim"] is report["promotion_authorized"] is False
    assert report["evidence"]["decision"] == "INCONCLUSIVE_DATA"
    sensitivity = report["evidence"]["sensitivity_evaluations"]
    assert set(sensitivity["primary"]) == set(AUDITS)
    assert sensitivity[NATIVE]["mcs90"]["alpha"] == .1
    assert sensitivity[NATIVE]["best_zero_shot"] in sensitivity[NATIVE]["dm"]
    assert sensitivity[NATIVE]["best_adapted"] in sensitivity[NATIVE]["dm"]
    assert set(sensitivity["secondary"]) == {"5", "22"}
    assert all(v["lag"] == 43 for v in sensitivity["secondary"]["22"][AUDITS[0]]["dm"].values())
    assert set(report["environment"]) >= {"python", "torch", "numpy", "pandas", "cuda", "gpu"}
    assert report["code_sha256"]["examples/intraday_rv_scale_free.py"]
    assert report["neural_arms"]["1"][SHUFFLED]["651"]["training_rank"]["samples"] > 0
    with np.load(ledger, allow_pickle=False) as arrays:
        assert arrays["horizons"].tolist() == [1, 5, 22]
        keys = set(arrays.files)
        for h in (1, 5, 22):
            for name in ("val", *AUDITS, NATIVE):
                prefix = f"h{h}/{name}/"
                fields = {"instrument", "asset_class", "origin_date", "origin_close", "label_end", "a22", "target_rv",
                          "target_full", "history_full", "target_rv10", "target_rv15", "oracle", "pooled_sf_har_ols_smear"}
                fields.update(ARMS)
                fields.update(f"{arm}_seed{s}" for arm in ARMS for s in SEEDS)
                assert {prefix + field for field in fields} <= keys
                np.testing.assert_array_equal(arrays[prefix + "oracle"], arrays[prefix + "target_rv"])
                assert np.all(arrays[prefix + "origin_close"] < arrays[prefix + "label_end"])
                expected = sum(arrays[prefix + f"{PRIMARY}_seed{s}"] for s in SEEDS) / 3
                np.testing.assert_array_equal(arrays[prefix + PRIMARY], expected)
    missing = tmp_path / "expired.npz"
    assert main([*args, "--max-seconds", "0", "--predictions-out", str(missing)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "INCOMPLETE" and receipt["evidence"] is None
    assert "validation" not in receipt and not missing.exists()
