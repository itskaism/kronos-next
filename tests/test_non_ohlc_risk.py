from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from kronos_ops.fx_evidence import holm_bonferroni
from kronos_ops.non_ohlc_risk import (
    ResidualMlp32x16, _balanced_batches, _mlp_pair, evaluate_risk_gate, fit_predict_ridge_sf,
    fit_predict_tail_logistic_ridge, run_e4_risk,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _instrument(symbol, domain, seed, signal):
    rng = np.random.default_rng(seed)
    n = 920
    dates = 1609459200 + 86400 * np.arange(n)
    close = dates + (17 * 3600 if domain == "gold" else 86400)
    innovations, z, noise = rng.normal(size=(3, n))
    h, rv = np.zeros(n), np.ones(n)
    for i in range(1, n):
        h[i] = 0.65 * h[i - 1] + 0.21 * np.log(rv[i - 1])
        rv[i] = np.exp(h[i] + 0.72 * innovations[i - 1] + 0.08 * noise[i])
    rv *= 1e-4
    jump = rv * np.exp(-np.logaddexp(0, -np.roll(innovations, 1)))
    sessions = {"date_epoch": dates, "close_at": close, "valid": np.ones(n, dtype=bool),
                "rv": rv, "ret": 0.01 * np.exp(0.5 * h) * z, "bv": rv - jump, "jump": jump}
    rows = np.arange(21, n - 1)
    history = np.lib.stride_tricks.sliding_window_view(rv, 22)[:-1]
    scale = history.mean(axis=1)
    std = np.log(np.column_stack((rv[rows], history[:, -5:].mean(axis=1), scale)))
    cjq = rng.normal(size=(len(rows), 18))
    cjq[:, 0] = h[rows + 1] + np.log(1e-4 / scale)
    micro = rng.normal(size=(len(rows), 8 if domain == "gold" else 15))
    if signal:
        micro += innovations[rows, None]
    data = {"instrument": np.full(len(rows), symbol), "asset_class": np.full(len(rows), domain),
            "origin_date": dates[rows], "origin_close": close[rows], "session_index": rows,
            "label_end": close[rows + 1], "target_rv": rv[rows + 1], "target_jump_ratio": jump[rows + 1] / scale,
            "a22": scale, "har_std_features": std, "har_cjq_features": cjq, "micro_features": micro,
            "full_features": np.column_stack((cjq, micro))}
    return sessions, data


def _domain(domain, signal=True):
    symbols = {"XAUUSD": 76} if domain == "gold" else {"BTCUSDT": 651, "ETHUSDT": 2025}
    sessions, records = {}, []
    for sym, seed in symbols.items():
        sessions[sym], data = _instrument(sym, domain, seed, signal)
        if sym == "ETHUSDT":
            data = {k: a[::2] for k, a in data.items()}
        records.append(data)
    pooled = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    splits = {}
    for name, (start, end) in {"fit": (21, 380), "neural_fit": (50, 380), "val": (381, 510),
                               "pre_audit": (21, 510), "audit": (511, 919)}.items():
        use = (pooled["session_index"] >= start) & (pooled["session_index"] < end)
        splits[name] = {k: a[use] for k, a in pooled.items()}
    return {"sessions": sessions, "splits": splits, "coverage": {}, "coverage_gate_passed": True}


def _run(signal):
    return run_e4_risk({d: _domain(d, signal) for d in ("gold", "crypto")}, steps=3, batch_size=32,
                       bootstrap_resamples=149, mcs_resamples=149)


@pytest.fixture(scope="module")
def aligned():
    return _run(True)


@pytest.fixture(scope="module")
def noise():
    return _run(False)


def test_scale_free_ridge_matches_sum_penalty_and_train_only_smearing():
    rng = np.random.default_rng(54)
    x = rng.normal(size=(320, 4))
    x[:, 2] = 0.1
    scale = np.exp(rng.normal(size=len(x)))
    y = scale * np.exp(x[:, 0] + 0.15 * rng.normal(size=len(x)))
    test = rng.normal(size=(40, 4)) + 2
    test_scale = scale[:len(test)]
    pred = fit_predict_ridge_sf(x, y, scale, test, test_scale, alpha=100.0)
    scaled = fit_predict_ridge_sf(x, y * 100, scale * 100, test, test_scale * 100, alpha=100.0)
    np.testing.assert_allclose(scaled / pred, 100.0, atol=1e-10, rtol=0)
    x, test = x[:, [0, 1, 3]], test[:, [0, 1, 3]]
    z = (x - x.mean(0)) / x.std(0)
    held = (test - x.mean(0)) / x.std(0)
    u = np.log(y / scale)
    beta = np.linalg.lstsq(np.vstack((z, 10 * np.eye(3))), np.r_[u - u.mean(), np.zeros(3)], rcond=None)[0]
    smear = np.exp(u - u.mean() - z @ beta).mean()
    np.testing.assert_allclose(pred, test_scale * smear * np.exp(u.mean() + held @ beta), rtol=1e-12)


def test_constant_ridge_is_an_unpenalized_smeared_intercept():
    x = np.ones((4, 2))
    rv = np.array([1.0, 2.0, 8.0, 5.0])
    result = fit_predict_ridge_sf(x, rv, np.ones(4), x[:2] * 99, [2, 3], alpha=100)
    np.testing.assert_allclose(result, [8.0, 12.0])
    with pytest.raises(ValueError, match="positive"):
        fit_predict_ridge_sf(x, rv, [1, 0, 1, 1], x, rv)


def test_zero_head_identity_parameter_count_and_masked_pair():
    with torch.random.fork_rng(devices=[]):
        features = torch.arange(84, dtype=torch.float32).reshape(4, 21)
        masked = features.clone()
        masked[:, 18:] = 0
        anchor = torch.tensor([0.1, 1.0, 3.0, 0.001])
        models = [ResidualMlp32x16(x.shape[1]) for x in (masked, features)]
        assert [sum(p.numel() for p in m.parameters()) for m in models] == [1249, 1249]
        for model, x in zip(models, (masked, features)):
            assert torch.equal(model(x, anchor), anchor)
    splits = _domain("gold")["splits"]
    fit, val = splits["fit"], splits["val"]
    fit["full_features"][:, 18:] = 1.0
    state = torch.random.get_rng_state()
    preds = _mlp_pair(fit, val, fit["a22"], val["a22"], steps=4, batch_size=32, device="cpu")
    assert torch.equal(state, torch.random.get_rng_state())
    np.testing.assert_array_equal(preds["mlp_ohlc"], preds["mlp_micro"])
    assert not np.array_equal(preds["mlp_micro"], val["a22"])


def test_unbalanced_panel_batches_give_each_symbol_equal_weight():
    labels = np.repeat(np.arange(3), [3, 36, 102])
    batches = _balanced_batches(labels, 12, 32, 76)
    counts = np.stack([np.bincount(labels[batch]) for batch in batches])
    assert np.all(np.ptp(counts, axis=1) == 1)
    np.testing.assert_array_equal(counts.sum(0), [128, 128, 128])


def test_temporally_aligned_micro_passes_both_domains(aligned):
    assert aligned["decision"] == "PASS", {d: s["means"] for d, s in aligned["domains"].items()}
    assert not aligned["selection_claim"] and not aligned["promotion_authorized"]
    assert len(aligned["primary_raw_pvalues"]) == 14
    for domain, data in aligned["domains"].items():
        assert all(aligned["clauses"][domain].values())
        assert "ridge_cjq_micro" in data["mcs"]["included"]
        assert "ridge_cjq_micro_shuffled" not in data["mcs"]["p_values"]
        scores = data["means"]
        best = min(scores[name]["qlike"] for name in aligned["mandatory_frontier"])
        assert scores["ridge_cjq_micro"]["qlike"] < 0.98 * best < scores["ridge_cjq_micro_shuffled"]["qlike"]
        for name, selection in data["ridge_selection"].items():
            validation = selection["val_qlike_by_alpha"]
            assert set(validation) == {1, 10, 100}
            assert selection["selected_alpha"] == min(validation, key=validation.get)
            assert min(validation.values()) == data["val_means"][name]["qlike"]
        for name in aligned["mandatory_frontier"]:
            contrast = data["primary_contrasts"][name]
            assert contrast["dm"]["lag"] == 43
            assert contrast["dm"]["n_dates"] == data["n_dates"]
            assert aligned["primary_raw_pvalues"][f"risk:{domain}", name] <= 0.05 / 14
            assert contrast["simultaneous_interval"][1] < 0
            assert all(contrast["sensitivity"][b]["simultaneous_interval"][1] < 0 for b in ("22", "66"))
        for arm in ("hist_gbdt", "mlp"):
            paired = data["paired_contrasts"][f"{arm}_micro"]
            diff = scores[f"{arm}_micro"]["qlike"] - scores[f"{arm}_ohlc"]["qlike"]
            assert paired["dm"]["mean_diff"] == pytest.approx(diff)


def test_noise_micro_fails_effect_gate(noise):
    assert noise["decision"] == "NO-GO"
    assert not any(group["improvement_2pct"] for group in noise["clauses"].values())


def test_tail_logistic_ridge_discriminates_signal_and_noise(aligned, noise):
    for domain in ("gold", "crypto"):
        tail = aligned["domains"][domain]["tail"]
        null = noise["domains"][domain]["tail"]
        prior = _domain(domain)["splits"]["pre_audit"]
        assert tail["q95_pre_audit"] == np.quantile(prior["target_jump_ratio"], 0.95)
        for metric in ("brier", "log_loss"):
            assert tail["models"]["tail_micro"][metric] < tail["models"]["tail_ohlc"][metric]
            assert tail["contrasts"][metric]["holm"]["rejected"]
            assert not null["contrasts"][metric]["holm"]["rejected"]
            assert tail["contrasts"][metric]["dm"]["n_dates"] == aligned["domains"][domain]["n_dates"]


def test_tail_logistic_constant_feature_preserves_base_rate():
    train = np.ones((100, 2))
    pred = fit_predict_tail_logistic_ridge(train, np.arange(100) < 5, train[:5] * 1e5, alpha=100.0)
    np.testing.assert_allclose(pred, 0.05, atol=1e-7)
    with pytest.raises(ValueError, match="both binary classes"):
        fit_predict_tail_logistic_ridge(train, np.zeros(len(train)), train[:2])


def test_external_holm_and_each_veto_are_binding_without_mutating_report(aligned):
    joint = holm_bonferroni({**aligned["primary_raw_pvalues"], ("alpha", "cash"): 0.3})
    assert evaluate_risk_gate(aligned, adjusted_pvalues=joint)["decision"] == "PASS"
    scalar = {k: v["adjusted_p"] for k, v in joint.items()}
    scalar["risk:gold", "mlp_ohlc"] = 0.051
    assert evaluate_risk_gate(aligned, adjusted_pvalues=scalar)["decision"] == "NO-GO"
    assert aligned["primary_adjusted_pvalues"]["gold"]["mlp_ohlc"] < 0.05
    for veto in ("mcs", "sensitivity", "shuffled"):
        report = deepcopy(aligned)
        data = report["domains"]["crypto"]
        if veto == "mcs":
            data["mcs"]["included"].remove("ridge_cjq_micro")
        elif veto == "sensitivity":
            data["primary_contrasts"]["cjq_wls_smear"]["sensitivity"]["66"]["simultaneous_interval"][1] = 0.0
        else:
            data["means"]["ridge_cjq_micro_shuffled"] = data["means"]["ridge_cjq_micro"]
            for name, contrast in data["primary_contrasts"].items():
                data["shuffled_contrasts"][name] = {**contrast, "holm": {"adjusted_p": 0.01}}
        assert evaluate_risk_gate(report)["decision"] == "NO-GO"


def test_inconclusive_coverage_leakage_and_failed_qmle_are_distinct():
    panel = {d: _domain(d) for d in ("gold", "crypto")}
    panel["gold"]["coverage_gate_passed"] = False
    assert run_e4_risk(panel)["decision"] == "INCONCLUSIVE_DATA"
    panel["gold"]["coverage_gate_passed"] = True
    assert run_e4_risk(panel, leakage_checks_passed=False)["decision"] == "INCONCLUSIVE_CONTROL"
    prior = panel["gold"]["splits"]["pre_audit"]
    prior["label_end"][-1] += 3 * 86400
    assert run_e4_risk(panel)["decision"] == "INCONCLUSIVE_CONTROL"
    prior["label_end"][-1] -= 3 * 86400
    for data in panel.values():
        for sessions in data["sessions"].values():
            sessions["ret"][:] = 0.0
    report = run_e4_risk(panel)
    assert report["decision"] == "INCONCLUSIVE_BASELINE"
    assert not report["integrity"]["all_garch_converged"]
    assert "degenerate" in report["domains"]["gold"]["garch"]["audit"]["XAUUSD"]["error"]
    assert not report["primary_raw_pvalues"]
