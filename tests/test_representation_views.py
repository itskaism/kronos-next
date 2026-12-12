import numpy as np
import pytest

from kronos_ops.representation_views import quantization_diagnostics, representation_views


def test_three_arms_equal_shape_and_mask():
    x = np.array([[[[.24, 10.], [.76, np.nan], [-4., 1.]]]], dtype=np.float32)
    m = np.isfinite(x)
    c, cm = representation_views(x, m, mode="continuous")
    q, qm = representation_views(x, m, mode="scalar_quantized")
    h, hm = representation_views(x, m, mode="hybrid")
    assert c.shape == q.shape == h.shape == (1, 1, 3, 4)
    np.testing.assert_array_equal(cm, qm)
    np.testing.assert_array_equal(cm, hm)
    np.testing.assert_array_equal(h[..., :2], c[..., :2])
    np.testing.assert_array_equal(h[..., 2:], q[..., :2])
    np.testing.assert_array_equal(q[0, 0, :, :2], [[0., 3.], [1., 0.], [-3., 1.]])
    changed = x.copy()
    changed[~m] = np.inf
    np.testing.assert_array_equal(h, representation_views(changed, m, mode="hybrid")[0])


def test_quantization_diagnostics_exclude_masked_values_and_report_tail():
    x = np.array([[[[4., np.nan], [-5., np.nan], [.24, np.nan]]]])
    result = quantization_diagnostics(x, np.isfinite(x))
    assert result["levels"] == 13
    assert result["channels"][0] == {"observed": 3, "clipped": 2, "codes_used": 3,
                                      "mae": pytest.approx(1.08), "tail_mae": 1.5}
    assert result["channels"][1] == {"observed": 0, "clipped": 0, "codes_used": 0,
                                      "mae": None, "tail_mae": None}


@pytest.mark.parametrize("kind", ["mode", "shape", "mask", "nan", "overflow", "channels", "budget"])
def test_invalid_views(kind):
    x = np.ones((2, 1, 2, 1))
    m = np.ones_like(x, dtype=bool)
    mode = "hybrid"
    if kind == "mode":
        mode = "BSQ"
    elif kind == "shape":
        x = x[0]
    elif kind == "mask":
        m = m.astype(int)
    elif kind == "nan":
        x[0, 0, 0, 0] = np.nan
    elif kind == "overflow":
        x[0, 0, 0, 0] = 1e100
    elif kind == "channels":
        x = np.ones((1, 1, 2, 33)); m = np.ones_like(x, dtype=bool)
    else:
        x = np.ones((1000, 2, 1001, 1)); m = np.ones_like(x, dtype=bool)
    with pytest.raises(ValueError):
        representation_views(x, m, mode=mode)


def test_optional_pilot_runs_three_matched_arms():
    from kronos_ops.context_training import run_context_return_pilot

    rng = np.random.default_rng(51)
    n = 30
    origin = np.tile(np.arange(n, dtype=np.int64) * 60, 2)
    end = origin[:, None] + 60
    x = rng.normal(size=(2*n, 1, 4, 2)).astype(np.float32)
    data = {"instrument": ["A"]*n+["B"]*n, "domain": ["fx"]*n+["crypto"]*n,
            "origin": origin, "label_end": end, "label_ready": end+1,
            "values": x, "observed": np.ones_like(x, dtype=bool),
            "return_target": x[:, 0, -1, :1]*.01, "provenance": "generated fixture"}
    args = dict(train_end=1200, test_end=1740, score_as_of=1741, quotas={"A": 10, "B": 10}, steps=2)
    default = run_context_return_pilot(data, **args)
    result = run_context_return_pilot(data, **args, representation_ablation=True)
    names = ["representation_continuous", "representation_scalar_quantized", "representation_hybrid"]
    assert "representation_diagnostics" not in default
    assert all(default["scores"][key] == result["scores"][key] for key in default["scores"])
    assert len({result["model_parameters"][name] for name in names}) == 1
    assert all(len(result["scores"][name]["quantiles"]) == len(result["test_keys"]) for name in names)
    assert result["representation_diagnostics"]["test"]["levels"] == 13
    assert result["update_schedule"] == default["update_schedule"]
    changed = dict(data, return_target=data["return_target"].copy())
    changed["return_target"][data["label_ready"].max(axis=1) > 1200] *= 20
    mutated = run_context_return_pilot(changed, **args, representation_ablation=True)
    assert all(result["scores"][name]["quantiles"] == mutated["scores"][name]["quantiles"] for name in names)
    assert not result["promotion_authorized"]
