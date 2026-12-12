import copy

import numpy as np
import pytest

from kronos_ops.context_fusion import MultiContextForecaster
from kronos_ops.context_multitask import binary_event_losses, run_context_multitask_pilot


EXPECTED_ARMS = {
    "single_return",
    "single_variance",
    "single_event",
    "multitask_attention",
    "multitask_concat",
    "multitask_primary",
    "multitask_mean",
    "multitask_permuted_context",
    "shuffled_labels",
}
EXPECTED_BASELINES = {
    "zero_return",
    "historical_quantiles",
    "baseline_variance",
    "train_event_rate",
}


def make_dataset(*, n=50, seed=18, planted=False):
    rng = np.random.default_rng(seed)
    origin = np.tile(np.arange(n, dtype=np.int64) * 60, 3)
    end = origin[:, None] + np.array([60, 120], dtype=np.int64)
    ready = end + 1
    rows = 3 * n
    if planted:
        signal = rng.uniform(-1.0, 1.0, size=rows).astype(np.float32)
        x = np.zeros((rows, 2, 8, 2), dtype=np.float32)
        x[:, 0, :, :] = 0.05 * rng.normal(size=(rows, 8, 2)).astype(np.float32)
        x[:, 1, :, 0] = signal[:, None]
        x[:, 1, :, 1] = (signal**2)[:, None]
        ret = np.column_stack([signal * 0.04, signal * 0.06]).astype(np.float64)
        var_base = np.full((rows, 2), 0.02, dtype=np.float64)
        var_target = var_base * np.exp(np.column_stack([0.8 * signal, 0.9 * signal]))
        evt = np.column_stack([(signal > 0.0).astype(np.float64), (signal > 0.1).astype(np.float64)])
        aux = np.column_stack([signal, -signal]).astype(np.float32)
    else:
        x = rng.normal(size=(rows, 2, 8, 2)).astype(np.float32)
        ret = (x[:, 1, -1, :] * 0.01).astype(np.float64)
        var_base = np.exp(rng.normal(-4.0, 0.2, size=(rows, 2)))
        var_target = var_base * np.exp(rng.normal(0.0, 0.25, size=(rows, 2)))
        evt = (rng.uniform(size=(rows, 2)) > 0.45).astype(np.float64)
        aux = rng.normal(size=(rows, 2)).astype(np.float32)
    return {
        "instrument": ["A"] * n + ["B"] * n + ["C"] * n,
        "domain": ["fx"] * n + ["crypto"] * n + ["equity"] * n,
        "origin": origin,
        "label_end": end,
        "label_ready": ready,
        "values": x,
        "observed": np.ones_like(x, dtype=bool),
        "auxiliary": aux,
        "auxiliary_observed": np.ones((rows, 2), dtype=bool),
        "return_target": ret,
        "variance_target": var_target,
        "variance_baseline": var_base,
        "event_target": evt,
        "provenance": "synthetic multitask fixture; not market data",
    }


def run_pilot(dataset, **overrides):
    kwargs = dict(
        train_end=1800,
        test_end=2940,
        score_as_of=2941,
        quotas={"A": 20, "B": 20},
        holdout_domains=("equity",),
        steps=4,
        batch_size=8,
        seed=0,
        block_length=4,
        bootstrap_draws=60,
    )
    kwargs.update(overrides)
    return run_context_multitask_pilot(dataset, **kwargs)


def test_binary_event_losses_proper_rules_and_validation():
    actual = np.array([[True, False], [False, True]])
    prob = np.array([[0.8, 0.2], [0.0, 1.0]])
    out = binary_event_losses(actual, prob)
    assert out["brier"].dtype == np.float64
    assert out["log_loss"].dtype == np.float64
    assert out["brier"].shape == (2, 2)
    np.testing.assert_allclose(out["brier"], [[0.04, 0.04], [0.0, 0.0]])
    expected_ll = np.array([
        [-np.log(0.8), -np.log(0.8)],
        [-np.log(1.0 - 1e-6), -np.log(1.0 - 1e-6)],
    ])
    np.testing.assert_allclose(out["log_loss"], expected_ll)

    # Strict proper scoring rule sanity: true probability beats shifted probability.
    y = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    p_true = np.full(6, 4.0 / 6.0)
    p_wrong = np.full(6, 0.25)
    assert binary_event_losses(y, p_true)["brier"].mean() < binary_event_losses(y, p_wrong)["brier"].mean()
    assert binary_event_losses(y, p_true)["log_loss"].mean() < binary_event_losses(y, p_wrong)["log_loss"].mean()

    for bad_actual, bad_prob in (
        ([0.0, 0.5], [0.5, 0.5]),
        ([0, 2], [0.5, 0.5]),
        ([0, np.nan], [0.5, 0.5]),
        ([0, 1], [-0.01, 0.5]),
        ([0, 1], [0.5, 1.01]),
        ([0, 1], [np.nan, 0.5]),
        ([0, 1], [True, False]),
        ([0, 1], [[0.5, 0.5]]),
    ):
        with pytest.raises(ValueError):
            binary_event_losses(bad_actual, bad_prob)

    with pytest.raises(ValueError):
        binary_event_losses([0, 1], [0.5, 0.5], eps=0.0)


def test_end_to_end_deterministic_multitask_with_heldout_domain():
    dataset = make_dataset()
    first = run_pilot(dataset)
    second = run_pilot(dataset)
    assert first == second
    assert first["selection_claim"] is False
    assert first["promotion_authorized"] is False
    assert first["domain_mapping"] == {"crypto": 0, "fx": 1}
    assert set(first["scores"]) == EXPECTED_ARMS
    assert set(first["baselines"]) == EXPECTED_BASELINES

    # Attention arms share matched parameter counts; concat/primary/mean differ as expected.
    params = first["model_parameters"]
    for arm in (
        "single_return",
        "single_variance",
        "single_event",
        "multitask_attention",
        "multitask_permuted_context",
        "shuffled_labels",
    ):
        assert params[arm] == params["multitask_attention"]
    assert params["multitask_primary"] == params["multitask_mean"]
    assert params["multitask_concat"] > params["multitask_primary"]

    n_test = len(first["test_keys"])
    for name, report in first["scores"].items():
        preds = report["predictions"]
        q = np.asarray(preds["return_quantiles"])
        v = np.asarray(preds["variance"])
        p = np.asarray(preds["event_probability"])
        assert q.shape == (n_test, 2, 3)
        assert v.shape == (n_test, 2)
        assert p.shape == (n_test, 2)
        assert np.isfinite(q).all() and (q[..., 1:] >= q[..., :-1]).all(), name
        assert np.isfinite(v).all() and (v > 0.0).all(), name
        assert np.isfinite(p).all() and ((p >= 0.0) & (p <= 1.0)).all(), name
        for key in (
            "return_pinball_by_domain",
            "variance_qlike_by_domain",
            "event_brier_by_domain",
            "event_log_loss_by_domain",
        ):
            assert set(report[key]) == {"crypto", "equity", "fx"}
        for key in (
            "return_pinball_mean",
            "variance_qlike_mean",
            "event_brier_mean",
            "event_log_loss_mean",
        ):
            assert np.isfinite(report[key])

    expected_pairs = {
        "multitask_attention_vs_single_return": {"return_pinball"},
        "multitask_attention_vs_single_variance": {"variance_qlike"},
        "multitask_attention_vs_single_event": {"event_brier", "event_log_loss"},
        "multitask_attention_vs_multitask_concat": {
            "return_pinball",
            "variance_qlike",
            "event_brier",
            "event_log_loss",
        },
        "multitask_attention_vs_multitask_primary": {
            "return_pinball",
            "variance_qlike",
            "event_brier",
            "event_log_loss",
        },
    }
    assert set(first["paired_differences"]) == set(expected_pairs)
    for pair_name, metrics in expected_pairs.items():
        assert set(first["paired_differences"][pair_name]) == metrics
        for metric_name, entry in first["paired_differences"][pair_name].items():
            lo, hi = entry["difference_interval"]
            assert np.isfinite(entry["difference_vs_baseline"])
            assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
            assert entry["plan_hash"] == first["bootstrap_plan"]["plan_hash"]
            assert entry["selection_claim"] is False


def test_leakage_control_mutating_post_cutoff_targets_leaves_predictions_bit_identical():
    clean = make_dataset()
    mutated = copy.deepcopy(clean)
    late_rows = mutated["label_ready"].max(axis=1) > 1800
    assert late_rows.any()
    mutated["return_target"][late_rows] = mutated["return_target"][late_rows] * 9.0 + 0.5
    mutated["variance_target"][late_rows] = mutated["variance_target"][late_rows] * 4.5 + 1e-3
    mutated["event_target"][late_rows] = 1.0 - mutated["event_target"][late_rows]

    a = run_pilot(clean)
    b = run_pilot(mutated)
    assert a["feature_scaling"] == b["feature_scaling"]
    assert a["auxiliary_scaling"] == b["auxiliary_scaling"]
    assert a["target_scaling"] == b["target_scaling"]
    assert a["loss_scales"] == b["loss_scales"]
    assert a["test_keys"] == b["test_keys"]
    for name in EXPECTED_ARMS:
        assert a["scores"][name]["predictions"] == b["scores"][name]["predictions"]
        assert a["scores"][name]["return_pinball_mean"] != b["scores"][name]["return_pinball_mean"]
        assert a["scores"][name]["variance_qlike_mean"] != b["scores"][name]["variance_qlike_mean"]
        assert a["scores"][name]["event_brier_mean"] != b["scores"][name]["event_brier_mean"]


def test_masked_auxiliary_channel_does_not_leak():
    dataset = make_dataset()
    dataset["auxiliary_observed"][:, 1] = False
    a = run_pilot(dataset, steps=2)
    dataset["auxiliary"][:, 1] = np.nan
    b = run_pilot(dataset, steps=2)
    assert a == b
    assert a["auxiliary_scaling"]["train_seen"][1] == 0


def test_planted_secondary_stream_signal_beats_primary_and_permuted_controls():
    dataset = make_dataset(n=70, seed=42, planted=True)
    report = run_context_multitask_pilot(
        dataset,
        train_end=2400,
        test_end=4140,
        score_as_of=4141,
        quotas={"A": 36, "B": 36},
        holdout_domains=("equity",),
        steps=24,
        batch_size=16,
        seed=7,
        block_length=4,
        bootstrap_draws=100,
    )
    scores = report["scores"]
    for strong in ("multitask_attention", "multitask_concat"):
        for weak in ("multitask_primary", "multitask_permuted_context"):
            assert scores[strong]["return_pinball_mean"] < scores[weak]["return_pinball_mean"]
            assert scores[strong]["variance_qlike_mean"] < scores[weak]["variance_qlike_mean"]
            assert scores[strong]["event_brier_mean"] < scores[weak]["event_brier_mean"]
            assert scores[strong]["event_log_loss_mean"] < scores[weak]["event_log_loss_mean"]

    vs_primary = report["paired_differences"]["multitask_attention_vs_multitask_primary"]
    for metric in ("return_pinball", "variance_qlike", "event_brier", "event_log_loss"):
        assert vs_primary[metric]["difference_vs_baseline"] < 0.0


@pytest.mark.parametrize(
    "kind",
    [
        "zero_variance_target",
        "negative_variance_target",
        "zero_variance_baseline",
        "negative_variance_baseline",
        "nonbinary_event_float",
        "nonbinary_event_int",
        "return_shape_mismatch",
        "variance_shape_mismatch",
        "event_shape_mismatch",
        "nan_return",
        "inf_variance_target",
        "nan_variance_baseline",
        "nan_event",
        "missing_provenance",
        "bad_steps",
        "bad_batch_size",
        "short_block_length",
    ],
)
def test_validation_and_negative_controls(kind):
    dataset = make_dataset()
    overrides = {}
    if kind == "zero_variance_target":
        dataset["variance_target"][0, 0] = 0.0
    elif kind == "negative_variance_target":
        dataset["variance_target"][0, 0] = -0.01
    elif kind == "zero_variance_baseline":
        dataset["variance_baseline"][0, 0] = 0.0
    elif kind == "negative_variance_baseline":
        dataset["variance_baseline"][0, 0] = -1e-4
    elif kind == "nonbinary_event_float":
        dataset["event_target"][0, 0] = 0.5
    elif kind == "nonbinary_event_int":
        dataset["event_target"] = dataset["event_target"].astype(np.int64)
        dataset["event_target"][0, 0] = 2
    elif kind == "return_shape_mismatch":
        dataset["return_target"] = dataset["return_target"][:, :1]
    elif kind == "variance_shape_mismatch":
        dataset["variance_target"] = dataset["variance_target"][:-1]
    elif kind == "event_shape_mismatch":
        dataset["event_target"] = dataset["event_target"][:, :1]
    elif kind == "nan_return":
        dataset["return_target"][5, 1] = np.nan
    elif kind == "inf_variance_target":
        dataset["variance_target"][5, 1] = np.inf
    elif kind == "nan_variance_baseline":
        dataset["variance_baseline"][5, 1] = np.nan
    elif kind == "nan_event":
        dataset["event_target"][5, 1] = np.nan
    elif kind == "missing_provenance":
        dataset["provenance"] = "   "
    elif kind == "bad_steps":
        overrides["steps"] = 0
    elif kind == "bad_batch_size":
        overrides["batch_size"] = 0
    elif kind == "short_block_length":
        overrides["block_length"] = 1
    with pytest.raises(ValueError):
        run_pilot(dataset, **overrides)


def test_invalid_fusion_mode_rejected():
    with pytest.raises(ValueError, match="fusion"):
        MultiContextForecaster(2, 8, 2, 2, patch=2, width=8, heads=2, fusion="weighted_sum")
