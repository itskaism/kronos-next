from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import torch

from examples.fx_cross_market_risk import main
from kronos_ops.fx_evidence import qlike_losses
from kronos_ops.fx_panel import ALL_CURRENCIES, HISTORY, TRANSFER_CURRENCIES, load_fx_panel
from kronos_ops.fx_risk import (
    ARM_SPECS, _donor_dates, _fit, _gather_batch_views, _grid_tensors, _predict, _prepare,
    _shuffle_dates, build_arm, run_fx_risk_study,
)
from kronos_ops.representation_views import MODES, representation_views


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _marks(audit_days=50, planted=False):
    rng = np.random.default_rng(813)
    dates = pd.DatetimeIndex(np.concatenate([
        pd.bdate_range(f"{year}-01-01", periods=n).values
        for year, n in ((2004, 144), (2005, 3000 if planted else 116), (2020, 60), (2023, audit_days))
    ]))
    returns = rng.normal(size=(len(dates), len(ALL_CURRENCIES)))
    if planted:
        # No primary history overlaps its own signal window or the preceding planted response.
        for t in range(144, len(dates) - 22, 48):
            magnitude = rng.choice([0.18, 2.5])
            returns[t - 21:t + 1, 1] = magnitude * rng.choice([-1, 1], size=22)
            returns[t + 1:t + 6, 0] = magnitude * rng.choice([-1, 1], size=5)
    fx = pd.DataFrame(np.exp(-np.cumsum(returns, axis=0) / 100), index=dates, columns=ALL_CURRENCIES)
    oil = pd.Series(70 * np.exp(rng.standard_normal(len(dates)).cumsum() / 100), index=dates)
    return fx, oil


def _csv(fx, oil):
    return (fx.rename_axis(index="Date", columns="Country").stack().rename("Exchange rate").to_csv(),
            oil.rename_axis("Date").rename("Price").to_csv())


@pytest.fixture(scope="module")
def panel():
    return load_fx_panel(*_csv(*_marks()))


def test_matched_budgets_and_frozen_head_only():
    counts = {}
    for name, spec in ARM_SPECS.items():
        model = build_arm(spec, seed=76)
        counts[name] = sum(p.numel() for p in model.parameters())
        if name == "residual_random_frozen":
            assert {k for k, p in model.named_parameters() if p.requires_grad} == {"head.weight", "head.bias"}
    assert len(counts) == 14
    assert max(counts.values()) / min(counts.values()) <= 1.03
    assert counts == {name: 7394 if name.startswith("residual_") else 7327 if name.startswith("attention")
                      else 7211 if name == "concat" else 7305 for name in ARM_SPECS}


@pytest.mark.parametrize("mode", MODES)
def test_gather_matches_numpy_including_masks_and_duplicate_primary(panel, mode):
    grids = _grid_tensors(panel, "cpu")
    sessions, currencies = torch.tensor([46, 93, 100]), torch.tensor([0, 5, 9])
    values, mask = _gather_batch_views(grids, sessions, currencies, mode=mode, streams_mode="all")
    expected = []
    for key in ("std_grid", "obs_grid"):
        windows = []
        for t, i in zip(sessions.tolist(), currencies.tolist()):
            sl = slice(t - HISTORY + 1, t + 1)
            fx = panel[f"fx_{key}"][sl]
            window = np.concatenate((fx[:, i:i + 1], fx[:, :8], panel[f"brent_{key}"][sl, None]), axis=1)
            if i < 8 and key == "obs_grid":
                window[:, i + 1] = False
            windows.append(window.transpose(1, 0, 2))
        expected.append(np.stack(windows))
    x, m = representation_views(*expected, mode=mode)
    np.testing.assert_array_equal(values.numpy(), x)
    np.testing.assert_array_equal(mask.numpy(), m)


def test_joint_donor_dates_no_wrap_and_label_permutation(panel):
    grids = _grid_tensors(panel, "cpu")
    dates = torch.tensor([50, 80, 290, 290])
    currencies = torch.tensor([2, 3, 4, 5])
    donors = torch.as_tensor(_donor_dates(len(panel["sessions"]), 651))
    assert torch.all(donors <= torch.arange(len(donors)) - 66)
    assert torch.all(donors >= torch.arange(len(donors)) - 252)
    for mode in ("delayed_66", "permuted_context"):
        x, mask = _gather_batch_views(grids, dates, currencies, mode="continuous", streams_mode=mode,
                                      donor_dates=donors)
        assert not mask[0, 1:].any() and not mask[1, 1:, :7].any()
        assert torch.equal(x[2, [1, 2, 9]], x[3, [1, 2, 9]])
        d = donors[290].item() if mode == "permuted_context" else 290 - 66
        assert torch.equal(x[2, 1, -1, :5], grids["fx_std_grid"][d, 0])
        assert torch.equal(x[2, 9, -1, :5], grids["brent_std_grid"][d])
    train = panel["splits"]["train"]
    shuffle = _shuffle_dates(train, 651)
    np.testing.assert_array_equal(np.sort(shuffle), np.arange(len(shuffle)))
    np.testing.assert_array_equal(train["currency_index"][shuffle], train["currency_index"])
    assert (train["origin"][shuffle] != train["origin"]).all()
    assert (np.ptp(train["origin"][shuffle].reshape(-1, 8), axis=1) == 0).all()


def test_planted_peer_variance_beats_missing_stale_and_falsified_controls():
    panel = load_fx_panel(*_csv(*_marks(audit_days=700, planted=True)))
    for name in ("train", "audit_in_universe"):
        split = panel["splits"][name]
        chosen = (split["currency_index"] == 0) & ((split["session_index"] - 144) % 48 == 0)
        panel["splits"][name] = {k: v[chosen] for k, v in split.items()}
    audit = panel["splits"]["audit_in_universe"]
    np.testing.assert_allclose(audit["variance"][:, 1], panel["variance_grid"][audit["session_index"], 1])
    rows, training, _ = _prepare(panel, "cpu")
    grids = _grid_tensors(panel, "cpu")
    train = panel["splits"]["train"]
    schedule = torch.as_tensor(np.random.default_rng(76).integers(len(train["origin"]), size=(48, 16)))
    donors = torch.as_tensor(_donor_dates(len(panel["sessions"]), 76))
    shuffle = torch.as_tensor(_shuffle_dates(train, 76))
    loss = {}
    for name in ("attention", "attention_no_secondary", "attention_delayed_66",
                 "attention_permuted_context", "attention_shuffled_labels"):
        spec = ARM_SPECS[name]
        model = build_arm(spec, seed=76)
        _fit(model, spec, grids, rows["train"], training, schedule, donors, shuffle, np.inf)
        model.train(False)
        out = _predict(model, spec, grids, rows["audit_in_universe"], donors, np.inf)
        loss[name] = qlike_losses(audit["variance"], out["variance"])[:, 1].mean()
    assert all(loss["attention"] < loss[k] for k in loss if k != "attention"), loss


@pytest.fixture(scope="module")
def replay(panel):
    return run_fx_risk_study(panel, seeds=(651,), steps=3, batch_size=16)


@pytest.mark.parametrize("mutation", ["none", "future", "transfer"])
def test_replay_and_isolation(panel, replay, mutation):
    fx, oil = _marks()
    audit = panel["splits"]["audit_in_universe"]
    t = audit["session_index"][8]
    rng = np.random.default_rng(19)
    if mutation == "future":
        fx.iloc[t + 1:] *= rng.uniform(.7, 1.3, size=fx.iloc[t + 1:].shape)
        oil.iloc[t + 1:] *= rng.uniform(.7, 1.3, size=len(oil) - t - 1)
    elif mutation == "transfer":
        fx.loc[:, list(TRANSFER_CURRENCIES)] *= rng.uniform(.7, 1.3, size=(len(fx), 3))
    other = run_fx_risk_study(load_fx_panel(*_csv(fx, oil)), seeds=(651,), steps=3, batch_size=16)
    for name in ARM_SPECS:
        original = replay["neural_arms"][name]["seeds"]["651"]
        assert original["weights_sha256"] == other["neural_arms"][name]["seeds"]["651"]["weights_sha256"]
        rows = audit["session_index"] <= t if mutation == "future" else slice(None)
        expected = replay["predictions"]["audit_in_universe"][name]
        actual = other["predictions"]["audit_in_universe"][name]
        for key in expected:
            np.testing.assert_array_equal(expected[key][rows], actual[key][rows])
    if mutation == "transfer":
        assert not np.array_equal(replay["predictions"]["audit_transfer"]["attention"]["variance"],
                                  other["predictions"]["audit_transfer"]["attention"]["variance"])


def test_expired_budget_never_publishes_a_partial_ensemble(panel):
    study = run_fx_risk_study(panel, max_seconds=0.0)
    assert study["status"] == "incomplete" and not study["predictions"]
    assert study["neural_arms"].keys() == ARM_SPECS.keys()


def test_offline_cli_complete_gate_and_frozen_floor_scores(tmp_path):
    fx, oil = _csv(*_marks(audit_days=245))
    fx_path, oil_path = tmp_path / "fx.csv", tmp_path / "oil.csv"
    fx_path.write_text(fx + "2026-01-02,Australia,BAD_2026\n")
    oil_path.write_text(oil + "2026-01-02,BAD_2026\n")
    report_path, ledger = tmp_path / "report.json", tmp_path / "ledger.npz"
    args = ["--fx", str(fx_path), "--brent", str(oil_path), "--device", "cpu", "--steps", "4", "--batch-size", "16",
            "--seeds", "76,651,2025", "--bootstrap-resamples", "20", "--mcs-resamples", "20",
            "--out", str(report_path), "--predictions-out", str(ledger),
            "--expected-fx-sha256", sha256(fx.encode()).hexdigest(),
            "--expected-brent-sha256", sha256(oil.encode()).hexdigest()]
    with pytest.raises(SystemExit, match="2"):
        main([*args[:-1], "0" * 64])
    torch.set_num_threads(4)
    try:
        assert main(args) == 0
    finally:
        torch.set_num_threads(1)
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete" and not report["promotion_authorized"] and not report["selection_claim"]
    assert report["panel_metadata"]["sources"]["fx"]["excluded_rows"] == 1
    assert report["statistical_champion"] == report["evidence"]["statistical_champion"]
    assert report["evidence"]["decision"] in ("PASS", "NO-GO")
    assert len(report["evidence"]["clauses"]) == 5
    assert report["quantization"]["levels"] == 13
    assert set(report["floor_sensitivity"]) == {"1e-08", "0.0001"}
    with np.load(ledger, allow_pickle=False) as data:
        for name in ARM_SPECS:
            key = f"audit_in_universe/{name}"
            seeds = [data[f"{key}_seed_{s}/variance"] for s in (76, 651, 2025)]
            np.testing.assert_array_equal(data[f"{key}/variance"], np.mean(seeds, axis=0, dtype=np.float64))
        for floor, evidence in report["floor_sensitivity"].items():
            assert evidence["statistical_champion"] == report["statistical_champion"]
            actual = data["audit_in_universe/variance"] - 1e-6 + float(floor)
            frozen = data["audit_in_universe/attention/variance"]
            qlike = qlike_losses(actual, frozen)[:, 1].mean()
            assert qlike == pytest.approx(evidence["panels"]["in_universe"]["means"]["attention"]["5"]["qlike"])
        metrics = report["neural_arms"]["attention"]["metrics"]["audit_transfer"]["5"]
        assert 0 <= metrics["coverage_80"] <= 1 and metrics["brier"] > 0 and metrics["pinball"] > 0
