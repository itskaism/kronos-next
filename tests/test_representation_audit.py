"""Offline E1 controls on planted signals, synthetic daily marks and tiny real Kronos modules."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from examples import weekly_representation_audit as weekly
from kronos_ops.checkpoint_manifest import recompute_checkpoint_manifest_hash
from kronos_ops.representation_audit import (
    effective_rank, evaluate_mechanism_gates, extract_kronos_representations,
    fit_eval_linear_probe, reconstruction_diagnostics,
)
from model import KronosPredictor
from model.kronos import calc_time_stamps
from tests.test_core_numerics import tiny_pair


@pytest.fixture(scope="module", autouse=True)
def tiny_inference():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(651)
            yield
    finally:
        torch.set_num_threads(threads)


def test_effective_rank_centered_spectra_and_smaller_gram():
    x = np.outer([1, 2, 5], np.arange(1, 11)) + 7.
    assert effective_rank(x) == {"effective_rank": 1., "pc1_share": 1., "samples": 3, "dim": 10}
    for d in (3, 12):
        orthogonal = np.pad(np.vstack((np.eye(3), -np.eye(3))), ((0, 0), (0, d - 3)))
        report = effective_rank(orthogonal + 11)
        assert report["effective_rank"] == pytest.approx(3.)
        assert report["pc1_share"] == pytest.approx(1 / 3)
    assert effective_rank(np.full((10, 6), .1)) == {"effective_rank": 0., "pc1_share": 0., "samples": 10, "dim": 6}
    with pytest.raises(ValueError, match="finite"):
        effective_rank([[1., np.nan]])


def _inputs():
    x = np.random.default_rng(651).normal(100., 3., (7, 10, 6))
    x[:, :, 4:] = 0.
    stamps = [pd.date_range("2019-02-01", periods=10, freq="W-FRI") + pd.Timedelta(weeks=i) for i in range(7)]
    return x, stamps


def test_exact_stages_full_histograms_chunking_and_shared_tokenizer():
    model, tokenizer = tiny_pair(dropout=.4)
    tokenizer.encoder[0].eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=8, clip=.7)
    modes = [(m, m.training) for root in (model, tokenizer) for m in root.modules()]
    x, times = _inputs()
    result = extract_kronos_representations(predictor, x, times, batch_size=3, absent_channels=("volume", "amount"))
    single = extract_kronos_representations(predictor, x, times, batch_size=1)
    assert all(m.training == mode for m, mode in modes)
    assert result["codebook"] == single["codebook"]
    dims = {"continuous_ohlc": 6, "quant_embed_raw": 4, "pre_sign_l2": 4, "post_sign_bits": 4,
            "initial_embedding": 16, "block_0": 16, "final_context": 16}
    stages = result["stages"]
    assert stages.keys() == dims.keys()
    for name, width in dims.items():
        assert stages[name].shape == (7, width) and stages[name].dtype == np.float64
        np.testing.assert_allclose(stages[name], single["stages"][name], atol=2e-6)
    stats = result["codebook"]
    assert stats["invalid_ohlc_share_after_repair"] == 0.
    _, mu, std, unclipped, clipped = zip(*(predictor._normalize_history(np.asfortranarray(w)) for w in x))
    assert stats["clipped_count"] == np.count_nonzero(np.abs(unclipped) > .7) > 0
    np.testing.assert_array_equal(stages["continuous_ohlc"], np.stack(clipped)[:, -1])
    np.testing.assert_allclose(np.linalg.norm(stages["pre_sign_l2"], axis=1), 1., atol=1e-6)
    np.testing.assert_allclose(stages["post_sign_bits"], np.sign(stages["pre_sign_l2"]) / 2, atol=1e-6)
    model.eval()
    tokenizer.eval()
    with torch.no_grad():
        ids = tokenizer.encode(torch.from_numpy(np.stack(clipped)), half=True)
        decoded = tokenizer.decode(ids, half=True).numpy().astype(float)
        stamp = torch.from_numpy(np.stack([calc_time_stamps(t[-8:]).to_numpy(dtype=np.float32) for t in times]))
        initial = model.embedding(ids) + model.time_emb(stamp)
        _, context, blocks = model.decode_s1(*ids, stamp, output_hidden_states=True)
    for key, expected in (("initial_embedding", initial), ("block_0", blocks[0]), ("final_context", context)):
        np.testing.assert_allclose(stages[key], expected[:, -1].numpy(), atol=2e-6)
    decoded = decoded * (np.asarray(std, dtype=float)[:, None] + 1e-5) + np.asarray(mu)[:, None]
    np.testing.assert_allclose(result["decoded_windows"], decoded, atol=5e-6)
    np.testing.assert_array_equal(result["raw_last_ohlc"], x[:, -1, :4])
    np.testing.assert_array_equal(result["decoded_last_ohlc"], result["decoded_windows"][:, -1, :4])
    np.testing.assert_array_equal(result["repaired_last_ohlc"], result["repaired_windows"][:, -1, :4])
    other = KronosPredictor(tiny_pair()[0], tokenizer, device="cpu", max_context=8, clip=.7)
    shared = extract_kronos_representations(other, x, times)
    for name, expected in zip(("s1_ids", "s2_ids"), ids):
        assert result[name].dtype == np.int64 and result[name].shape == (7, 8)
        np.testing.assert_array_equal(result[name], expected.numpy())
        np.testing.assert_array_equal(result[name], shared[name])
    joint = ids[0].numpy() + 4 * ids[1].numpy()
    for key, tokens in (("s1", ids[0].numpy()), ("s2", ids[1].numpy()), ("joint", joint)):
        freq = np.bincount(tokens.ravel()) / tokens.size
        p = freq[freq > 0]
        entropy = -(p * np.log(p)).sum()
        assert stats[key]["entropy_nats"] == pytest.approx(entropy)
        assert stats[key]["perplexity"] == pytest.approx(np.exp(entropy))
        assert stats[key]["top_10_mass"] == pytest.approx(sum(sorted(p)[-10:]))
    np.testing.assert_array_equal(stats["bit_positive_rate"], [np.mean((joint >> i) % 2) for i in range(4)])


def test_stamp_ablation_and_shift_change_context_not_tokens():
    predictor = KronosPredictor(*tiny_pair(), device="cpu")
    x, times = _inputs()
    real, none, shifted = [extract_kronos_representations(predictor, x, times, stamp_mode=mode)
                           for mode in ("real", "none", "shifted_13w")]
    reference = extract_kronos_representations(predictor, x, [t + pd.Timedelta(weeks=13) for t in times])
    for control in (none, shifted):
        for key in ("s1_ids", "s2_ids"):
            np.testing.assert_array_equal(real[key], control[key])
        for key in ("initial_embedding", "final_context"):
            assert not np.allclose(real["stages"][key], control["stages"][key])
    np.testing.assert_array_equal(shifted["stages"]["final_context"], reference["stages"]["final_context"])
    ids = [torch.from_numpy(none[key]) for key in ("s1_ids", "s2_ids")]
    with torch.no_grad():
        expected = predictor.model.embedding(ids)[:, -1].numpy()
    np.testing.assert_array_equal(none["stages"]["initial_embedding"], expected)


def test_invalid_extraction_and_restore_after_error():
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu")
    x, times = _inputs()
    with pytest.raises(ValueError, match="stamp_mode"):
        extract_kronos_representations(predictor, x, times, stamp_mode="unknown")
    with pytest.raises(ValueError, match="finite"):
        extract_kronos_representations(predictor, x[:, :, :4], times)
    with pytest.raises(ValueError, match="increase"):
        extract_kronos_representations(predictor, x, [t[::-1] for t in times])
    model.configure_timeframes(["H1"])
    tokenizer.encoder[0].eval()
    modes = [(m, m.training) for root in (model, tokenizer) for m in root.modules()]
    with pytest.raises(ValueError, match="Conditioned model"):
        extract_kronos_representations(predictor, x, times, stamp_mode="none")
    assert all(m.training == mode for m, mode in modes)


def test_reconstruction_energy_ties_train_threshold_and_nonpositive_prices():
    raw = np.ones((6, 4, 6))
    raw[:, -1, 3] = [1., 2., 2., 4., 8., 16.]
    raw[:, -1, 1] = 16.
    decoded = raw.copy()
    decoded[:, -1, 3] = np.sqrt(raw[:, -1, 3])
    decoded[:, -1, 1] = 8.
    decoded[:, :-2] = 0.
    mask = np.arange(6) < 4
    report = reconstruction_diagnostics(raw, decoded, mask)
    assert report["train_q90"] == pytest.approx(1.7 * np.log(2.))
    assert report["log_range_mae"] == pytest.approx(np.log(2.))
    assert report["squared_return_energy_ratio"] == pytest.approx(.25)
    assert report["return_spearman"] == pytest.approx(1.)
    assert report["top_decile_abs_move_recall"] == pytest.approx(1 / 3)
    decoded[-1, -1, 2] = 0.
    report = reconstruction_diagnostics(raw, decoded, mask)
    assert report["nonpositive_decoded_rows"] == 1 and report["top_decile_abs_move_recall"] == 0.
    decoded[:, -1, 3] = 0.
    report = reconstruction_diagnostics(raw, decoded, mask)
    assert report["return_spearman"] is None and report["log_range_mae"] is None
    json.dumps(report, allow_nan=False)


def _fit(x, y, kind, **kwargs):
    base = np.ones((len(y), 1))
    train, val, test = np.split(x, (160, 200)) if x is not None else (None,) * 3
    return fit_eval_linear_probe(train, y[:160], val, y[160:200], test, y[200:], base_train=base[:160],
                                 base_val=base[160:200], base_test=base[200:], target_kind=kind, **kwargs)


def test_pca_and_predictions_ignore_evaluation_targets_and_training_ignores_future_features():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(240, 20))
    y = x[:, 2] - 2. * x[:, 0]
    first = _fit(x, y, "log_variance")
    y[160:] += 1.
    second = _fit(x, y, "log_variance")
    np.testing.assert_array_equal(first["weights"], second["weights"])
    assert 0. < first["pca_explained_variance_ratio"] == second["pca_explained_variance_ratio"] < 1.
    for key in ("val", "test"):
        np.testing.assert_array_equal(first[key]["predictions"], second[key]["predictions"])
        assert first[key]["mean_losses"] != second[key]["mean_losses"]
    x[200:] *= 1000.
    changed = _fit(x, y, "log_variance")
    np.testing.assert_array_equal(first["weights"], changed["weights"])
    np.testing.assert_array_equal(first["val"]["predictions"], changed["val"]["predictions"])
    errors = y[200:] - changed["test"]["predictions"]
    assert np.abs(changed["test"]["predictions"]).max() == 30.
    np.testing.assert_allclose(changed["test"]["losses"]["qlike"], np.exp(errors) - errors - 1.)
    np.testing.assert_allclose(changed["test"]["losses"]["log_mse"], errors ** 2)


@pytest.mark.parametrize("kind", ["log_range", "log_return"])
def test_ridge_unpenalized_intercept_and_bsq_amplitude_control(kind):
    rng = np.random.default_rng(11)
    angle = rng.uniform(.1, 1.4, 240)
    pre = np.column_stack((np.cos(angle), np.sin(angle)))
    post = np.sign(pre) / np.sqrt(2.)
    y = 2. + pre[:, 0]
    before, after, har = (_fit(x, y, kind) for x in (pre, post, None))
    np.testing.assert_allclose(after["test"]["predictions"], y[:160].mean())
    np.testing.assert_allclose(after["test"]["predictions"], har["test"]["predictions"], rtol=1e-12, atol=1e-12)
    assert before["test"]["mean_losses"]["mae"] < .15 * after["test"]["mean_losses"]["mae"]
    np.testing.assert_allclose(before["test"]["losses"]["mse"], (y[200:] - before["test"]["predictions"]) ** 2)


def test_binary_logistic_converges_with_exact_prior_and_proper_losses():
    x = np.random.default_rng(12).normal(size=(240, 1))
    y = (x[:, 0] > .8).astype(float)
    fitted, har = (_fit(a, y, "downside_event") for a in (x, None))
    assert 1 < fitted["iterations"] < 50
    np.testing.assert_allclose(har["test"]["predictions"], y[:160].mean(), atol=1e-10)
    p = fitted["test"]["predictions"]
    assert fitted["test"]["mean_losses"]["brier"] < har["test"]["mean_losses"]["brier"]
    np.testing.assert_allclose(fitted["test"]["losses"]["brier"], (y[200:] - p) ** 2)
    np.testing.assert_allclose(fitted["test"]["losses"]["log_loss"], -np.log(np.where(y[200:], p, 1 - p)))
    with pytest.raises(ValueError, match="both classes"):
        _fit(x, np.zeros(len(y)), "downside_event")


def _gate_inputs():
    def losses(value, rank=8.):
        return {"val": np.full(32, value), "audit": np.full(32, value), "effective_rank": rank}
    results, origins, ends = {}, {}, {}
    for domain in ("fx", "oil"):
        results[domain] = {"har": losses(1.), "pairs": {name: {
            "pre_sign_l2": losses(.96), "post_sign_bits": losses(1.),
            "block_0": losses(.95), "block_1": losses(.95), "block_2": losses(1., 4.)}
            for name in ("base", "mini", "small")}}
        origins[domain] = {k: pd.date_range(start, periods=32, freq="W-FRI")
                           for k, start in (("val", "2020-01-01"), ("audit", "2023-01-01"))}
        ends[domain] = {k: v + pd.Timedelta(weeks=1) for k, v in origins[domain].items()}
    return results, {"origins": origins, "label_ends": ends, "resamples": 100}


def test_gates_require_both_domains_and_splits_and_validation_only_tiebreaks():
    results, kwargs = _gate_inputs()
    positive = evaluate_mechanism_gates(results, **kwargs)
    assert all(p["bsq_bottleneck"] and p["layer_collapse"] for p in positive["pairs"].values())
    assert positive["winner"] == {"pair_name": "mini", "layer_name": "block_0", "mean_val_qlike_relative_to_har": .95}
    assert positive["promotion_authorized"] is positive["selection_claim"] is False
    oil = results["oil"]["pairs"]
    oil["small"]["pre_sign_l2"]["audit"][:] = .99
    oil["base"]["pre_sign_l2"]["val"][:] = np.repeat([.4, 1.4], 16)
    oil["base"]["block_2"]["effective_rank"] = 4.01
    oil["small"]["block_2"]["val"][:] = .96
    oil["small"]["block_2"]["audit"][:] = .01
    negative = evaluate_mechanism_gates(results, **kwargs)
    assert negative["winner"] == positive["winner"]
    for pair in ("base", "small"):
        assert not negative["pairs"][pair]["bsq_bottleneck"]
        assert not negative["pairs"][pair]["layer_collapse"]
    assert negative["pairs"]["mini"]["bsq_bottleneck"]
    oil["base"]["block_1"]["val"][:] = .90
    assert evaluate_mechanism_gates(results, **kwargs)["winner"]["layer_name"] == "block_1"


def _marks():
    days = pd.bdate_range("2010-01-01", "2026-02-01")
    changes = np.random.default_rng(123).normal(0., .01, size=len(days))
    return pd.Series(100. * np.exp(changes.cumsum()), index=days)


def test_weekly_targets_ewma_har_and_strict_calendar_boundaries():
    marks = _marks()
    data = weekly.weekly_cohort(marks)
    masks = data["masks"]
    for key, (start, stop) in weekly.PARTITIONS.items():
        labels = data["label_ends"][masks[key]]
        assert labels.year.min() == start and labels.year.max() == stop
    for a, b in (("train", "val"), ("val", "audit")):
        assert data["label_ends"][masks[a]].max() < data["origins"][masks[b]].min()
    origin = pd.Timestamp("2021-06-11")
    row = data["origins"].get_loc(origin)
    assert data["label_ends"][row] == origin + pd.Timedelta(weeks=1)
    week = marks.loc["2021-06-14":"2021-06-18"].to_numpy()
    targets = data["targets"]
    assert targets["log_variance"][row] == pytest.approx(np.log(np.square(np.diff(np.log(week))).sum()))
    assert targets["log_return"][row] == pytest.approx(np.log(week[-1] / week[0]))
    assert targets["log_range"][row] == pytest.approx(np.log(week.max() / week.min()))
    weeks = marks.loc[:origin].to_numpy()[1:].reshape(-1, 5)
    v = np.square(np.diff(np.log(weeks), axis=1)).sum(axis=1)
    ewma = v[0]
    for value in v[1:]:
        ewma = .94 * ewma + .06 * value
    assert targets["downside_event"][row] == (targets["log_return"][row] < -1.645 * np.sqrt(ewma))
    expected = [np.log(v[-1]), np.log(v[-4:]).mean(), np.log(v[-16:]).mean(),
                np.log(weeks[-1].max() / weeks[-1].min()), *(np.log(weeks[-1, -1] / weeks[-k-1, -1]) for k in (1, 4, 16))]
    np.testing.assert_allclose(data["har"][row], expected)
    changed = marks.copy()
    changed.loc[changed.index > origin] *= np.linspace(1., 4., (changed.index > origin).sum())
    other = weekly.weekly_cohort(changed)
    for key in ("har", "windows", "scale"):
        np.testing.assert_array_equal(data[key][:row + 1], other[key][:row + 1])
    assert targets["log_variance"][row] != other["targets"]["log_variance"][row]
    marks = marks.drop(pd.bdate_range("2021-06-14", "2021-06-16"))
    marks.loc["2024-01-08":"2024-01-12"] = 10.
    excluded = weekly.weekly_cohort(marks)
    assert excluded["excluded"]["val"]["fewer_than_three_marks"] == 1
    assert excluded["excluded"]["audit"]["nonpositive_variance"] == 1
    assert origin not in excluded["origins"]
    assert pd.Timestamp("2024-01-12") not in excluded["label_ends"]


def test_cached_synthetic_pair_verifies_both_artifacts_before_use(tmp_path, monkeypatch, capsys):
    from huggingface_hub import constants

    manifest_name = weekly.MANIFESTS["mini"]
    manifest = json.loads((weekly.ROOT / "evidence" / manifest_name).read_text())
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(weekly, "ROOT", tmp_path)
    pair = tiny_pair()
    for art, module in zip(manifest["artifacts"], pair, strict=True):
        repo = "models--" + art["repo_id"].replace("/", "--")
        directory = tmp_path / repo / "snapshots" / art["revision"]
        module.save_pretrained(directory)
        for record in art["files"]:
            if record["path"] in ("config.json", "model.safetensors"):
                path = directory / record["path"]
                record.update(sha256=weekly.digest(path), size_bytes=path.stat().st_size)
    manifest["manifest_hash"] = recompute_checkpoint_manifest_hash(manifest)
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / manifest_name).write_text(json.dumps(manifest))
    loaded = weekly.load_pair("mini", "cpu")
    assert not capsys.readouterr().out
    for original, restored in zip(pair, (loaded.model, loaded.tokenizer)):
        torch.testing.assert_close(original.state_dict(), restored.state_dict(), rtol=0., atol=0.)
    (directory / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatched checkpoint bytes: .*Tokenizer-2k/model.safetensors"):
        weekly.load_pair("mini", "cpu")


def test_synthetic_two_domain_audit_runs_every_control_and_rejects_token_mismatch(monkeypatch):
    def compact(marks):
        data = weekly.weekly_cohort(marks)
        rows = np.concatenate([np.flatnonzero(mask)[:n] for mask, n in zip(data["masks"].values(), (96, 16, 16))])
        for key in ("origins", "label_ends", "windows", "timestamps", "har", "scale"):
            data[key] = data[key][rows]
        for key in ("masks", "targets"):
            data[key] = {name: values[rows] for name, values in data[key].items()}
        return data
    marks = _marks()
    cohorts = {"eurusd": compact(marks), "brent": compact(10000. / marks)}
    shared = tiny_pair()[1]
    def load(name, device):
        model, tokenizer = tiny_pair()
        return KronosPredictor(model, tokenizer if name == "mini" else shared, device=device, max_context=weekly.WINDOW)
    monkeypatch.setattr(weekly, "load_pair", load)
    report = weekly.audit_cohorts(cohorts, "cpu")
    json.dumps(report, default=weekly._json_array, allow_nan=False)
    for domain in report["domains"].values():
        assert domain["shared_tokenizer_ids_identical"]
        assert domain["controls"].keys() == {"har_plus_scale", "small_plus_scale", "full_dim", "none",
                                             "shifted_13w", "shuffled_labels", "random_frozen"}
        regular = domain["pairs"]["small"]["stages"]["block_0"]["targets"]["log_variance"]["val"]
        for control in ("random_frozen", "shuffled_labels", "none", "shifted_13w"):
            other = domain["controls"][control]["targets"]["log_variance"]["val"]
            assert not np.allclose(regular["predictions"], other["predictions"])
    monkeypatch.setattr(weekly, "load_pair", lambda name, device: KronosPredictor(*tiny_pair(), device=device))
    with pytest.raises(ValueError, match="shared tokenizer IDs"):
        weekly.audit_cohorts(cohorts, "cpu")
