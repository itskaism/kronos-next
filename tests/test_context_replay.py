import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from kronos_ops.context_replay import forecast_context_candidate
from kronos_ops.context_snapshot import decode_context_forecast_snapshot, decode_context_snapshot
from kronos_ops.context_training import run_context_return_pilot


def encoded(value):
    raw = json.dumps(value, allow_nan=False).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def input_snapshot():
    n = 30
    origins = np.tile(np.arange(n, dtype=np.int64)*60, 3)
    ends = origins[:, None] + np.array([60, 120])
    rng = np.random.default_rng(51)
    x = rng.normal(size=(3*n, 2, 4, 2))
    observed = np.ones_like(x, dtype=bool)
    observed[:, 1, 1, 0] = False
    aux = rng.normal(size=(3*n, 2))
    aux_seen = np.ones_like(aux, dtype=bool)
    aux_seen[:2*n, 1] = False  # No training support for this channel.
    return {"schema_version": 1, "metadata": {"kind": "synthetic", "source": "fixture",
            "rights_reference": "generated", "source_manifest_sha256": "a"*64,
            "stream_ids": ["primary", "secondary"], "feature_names": ["r", "v"],
            "horizon_ids": ["1h", "2h"], "auxiliary_names": ["factor_a", "factor_b"]},
            "rows": {"instrument": ["A"]*n+["B"]*n+["C"]*n,
                     "domain": ["fx"]*n+["crypto"]*n+["equity"]*n,
                     "origin": origins.tolist(), "label_end": ends.tolist(), "label_ready": (ends+1).tolist(),
                     "return_target": (x[:, 1, -1, :]*.01).tolist(), "values": x.tolist(), "observed": observed.tolist(),
                     "auxiliary": aux.tolist(), "auxiliary_observed": aux_seen.tolist()}}


@pytest.fixture(scope="module", params=["domain_adapted", "representation_hybrid"])
def trained(request):
    obj = input_snapshot()
    raw, digest = encoded(obj)
    data, _ = decode_context_snapshot(raw, expected_sha256=digest)
    data["protocol_sha256"] = "b"*64
    result = run_context_return_pilot(data, train_end=1200, test_end=1740, score_as_of=1741,
                                      quotas={"A": 10, "B": 10}, holdout_domains=("equity",), steps=2,
                                      representation_ablation=request.param.startswith("representation"), retain_arm=request.param)
    lookup = {(symbol, stamp): i for i, (symbol, stamp) in enumerate(zip(obj["rows"]["instrument"], obj["rows"]["origin"]))}
    ix = [lookup[tuple(k)] for k in result["test_keys"]]
    future = copy.deepcopy(obj)
    future["metadata"]["source_manifest_sha256"] = "c"*64
    future["rows"] = {k: [v[i] for i in ix] for k, v in obj["rows"].items() if k not in ("label_ready", "return_target")}
    return result, future


def replay(result, future, **changes):
    raw, digest = encoded(future)
    bundle = result["research_checkpoint"]
    args = {"expected_bundle_sha256": bundle["bundle_sha256"], "snapshot": raw, "expected_snapshot_sha256": digest}
    return forecast_context_candidate(bundle, **(args | changes))


def test_real_retained_pilot_replays_without_labels_and_preserves_rng(trained):
    result, future = trained
    bundle = result["research_checkpoint"]
    assert bundle["model_spec"]["protocol_sha256"] == "b"*64
    before = torch.random.get_rng_state().clone()
    forecast = replay(result, future)
    assert torch.equal(before, torch.random.get_rng_state())
    assert forecast["keys"] == result["test_keys"]
    assert "actual" not in forecast and "equity" in forecast["domains"]
    np.testing.assert_allclose(forecast["quantiles"], result["scores"][bundle["model_spec"]["arm"]]["quantiles"],
                               rtol=1e-6, atol=1e-8)
    assert forecast["research_use_only"] and not forecast["promotion_authorized"]


def test_masked_and_never_trained_feature_changes_are_invariant(trained):
    result, future = trained
    a = replay(result, future)
    changed = copy.deepcopy(future)
    for row in changed["rows"]["values"]:
        row[1][1][0] = None
    for row in changed["rows"]["auxiliary"]:
        row[1] = 100000.
    b = replay(result, changed)
    assert a["quantiles"] == b["quantiles"]
    assert a["input_snapshot_sha256"] != b["input_snapshot_sha256"]


@pytest.mark.parametrize("kind", ["label", "schema", "kind", "domain", "early", "target", "duplicate", "missing", "bundle", "snapshot"])
def test_refuse_invalid_or_mismatched_inputs(trained, kind):
    result, future = trained
    future = copy.deepcopy(future)
    kwargs = {}
    if kind == "label":
        future["rows"]["return_target"] = [[0., 0.]]*len(future["rows"]["origin"])
    elif kind == "schema":
        future["metadata"]["feature_names"].reverse()
    elif kind == "kind":
        future["metadata"]["kind"] = "market"
    elif kind == "domain":
        future["rows"]["domain"] = ["crypto" if sym == "A" else dom for sym, dom in zip(future["rows"]["instrument"], future["rows"]["domain"])]
    elif kind == "early":
        future["rows"]["origin"][0] = 1200
    elif kind == "target":
        future["rows"]["label_end"][0][0] = future["rows"]["origin"][0]
    elif kind == "duplicate":
        future["rows"]["origin"][1] = future["rows"]["origin"][0]
    elif kind == "missing":
        future["rows"]["observed"][0][0] = [[False, False]]*4
    elif kind == "bundle":
        kwargs["expected_bundle_sha256"] = "0"*64
    else:
        kwargs["expected_snapshot_sha256"] = "0"*64
    with pytest.raises(ValueError):
        replay(result, future, **kwargs)


def test_snapshot_decoder_does_not_accept_labelled_bytes():
    raw, digest = encoded(input_snapshot())
    with pytest.raises(ValueError, match="row schema"):
        decode_context_forecast_snapshot(raw, expected_sha256=digest)


def test_cli_forecast_and_later_score(trained, tmp_path, capsys):
    from examples.v2_context_replay import main

    result, future = trained
    bundle = result["research_checkpoint"]
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_bytes(encoded(bundle)[0])
    snapshot_path = tmp_path / "snapshot.json"
    raw, digest = encoded(future)
    snapshot_path.write_bytes(raw)
    assert main(["forecast", "--bundle", str(bundle_path), "--bundle-sha256", bundle["bundle_sha256"],
                 "--snapshot", str(snapshot_path), "--snapshot-sha256", digest]) == 0
    forecast_bytes = capsys.readouterr().out.encode()
    forecast_path = tmp_path / "forecast.json"
    forecast_path.write_bytes(forecast_bytes)
    receipt = json.loads(forecast_bytes)
    assert receipt["keys"] == result["test_keys"]
    baseline = copy.deepcopy(receipt)
    baseline["model_sha256"] = "d"*64
    baseline["quantiles"] = np.zeros_like(receipt["quantiles"]).tolist()
    base_path = tmp_path / "zero.json"
    base_bytes, base_hash = encoded(baseline)
    base_path.write_bytes(base_bytes)
    outcomes = {"schema_version": 1, "input_snapshot_sha256": digest, "keys": receipt["keys"],
                "label_end": receipt["label_end"], "label_ready": (np.asarray(receipt["label_end"])+1).tolist(),
                "actual": result["actual"]}
    outcome_path = tmp_path / "outcomes.json"
    outcome_bytes, outcome_hash = encoded(outcomes)
    outcome_path.write_bytes(outcome_bytes)
    assert main(["score", "--forecast", "candidate", str(forecast_path), hashlib.sha256(forecast_bytes).hexdigest(),
                 "--forecast", "zero", str(base_path), base_hash, "--outcomes", str(outcome_path),
                 "--outcomes-sha256", outcome_hash, "--score-as-of", "1741", "--baseline", "zero"]) == 0
    scores = json.loads(capsys.readouterr().out)
    assert scores["scored_counts"] == [len(receipt["keys"])]*2
    assert scores["scores"]["zero"]["difference_vs_baseline"] == [0., 0.]
