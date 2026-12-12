import copy
import hashlib
import json

import pytest

from kronos_ops.context_outcomes import score_context_forecasts


def encoded(value):
    raw = json.dumps(value, allow_nan=False).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def fixture():
    f = {"schema_version": 1, "kind": "context_return_forecast", "model_sha256": "a"*64,
         "input_snapshot_sha256": "b"*64, "feature_schema": {"kind": "synthetic", "stream_ids": ["primary"],
         "feature_names": ["r"], "horizon_ids": ["1h", "2h"], "auxiliary_names": []},
         "keys": [["A", 10], ["A", 20], ["B", 10]], "domains": ["FX", "FX", "crypto"],
         "label_end": [[15, 19], [25, 29], [15, 19]], "levels": [.1, .5, .9],
         "quantiles": [[[0., 1., 2.], [0., 1., 2.]]]*3, "runtime": {"device": "cpu"},
         "research_use_only": True, "promotion_authorized": False}
    b = copy.deepcopy(f)
    b["model_sha256"] = "c"*64
    b["quantiles"] = [[[0., 0., 0.], [0., 0., 0.]]]*3
    o = {"schema_version": 1, "input_snapshot_sha256": f["input_snapshot_sha256"], "keys": f["keys"],
         "label_end": f["label_end"], "label_ready": [[16, 30], [26, None], [16, 20]],
         "actual": [[1., 50.], [2., None], [0., 1.]]}
    return f, b, o


def score(f, b, o, cutoff=26):
    raw, digest = encoded(o)
    return score_context_forecasts({"candidate": encoded(f), "zero": encoded(b)}, outcomes=raw,
                                    outcomes_sha256=digest, score_as_of=cutoff, baseline="zero")


def test_exact_paired_scoring_preserves_planned_and_delayed_cells():
    f, b, o = fixture()
    r = score(f, b, o)
    assert r["keys"] == f["keys"] and r["scored_counts"] == [3, 1]
    assert r["late_counts"] == [0, 1] and r["missing_counts"] == [0, 1]
    assert r["actual"] == [[1., None], [2., None], [0., 1.]]
    assert r["scores"]["candidate"]["pinball_by_origin"][0][0] == pytest.approx(1/15)
    assert r["scores"]["candidate"]["coverage"] == [1., 1.]
    assert r["scores"]["candidate"]["mean_width"] == [2., 2.]
    assert r["scores"]["candidate"]["difference_vs_baseline"][1] == pytest.approx(1/15-.5)
    assert r["scores"]["zero"]["difference_vs_baseline"] == [0., 0.]
    assert r["scores"]["candidate"]["mean_pinball_by_domain"]["FX"][1] is None
    assert not r["promotion_authorized"]


def test_future_outcome_mutation_does_not_change_scores_at_earlier_cutoff():
    f, b, o = fixture()
    a = score(f, b, o)
    o["actual"][0][1] = -1000.
    c = score(f, b, o)
    assert a["scores"] == c["scores"] and a["actual"] == c["actual"]
    assert a["outcomes_sha256"] != c["outcomes_sha256"]
    assert score(f, b, o, cutoff=30)["scored_counts"] == [3, 2]


def test_no_delivered_outcomes_produces_null_scores_not_zeros():
    f, b, o = fixture()
    r = score(f, b, o, cutoff=0)
    assert r["scored_counts"] == [0, 0]
    assert r["scores"]["candidate"]["mean_pinball"] == [None, None]


@pytest.mark.parametrize("kind", ["reordered", "end", "schema", "crossing", "missing_row", "early", "bool", "unknown", "digest"])
def test_reject_mismatched_cohort_and_invalid_outcomes(kind):
    f, b, o = fixture()
    if kind == "reordered":
        b["keys"] = [b["keys"][2], *b["keys"][:2]]
        b["label_end"] = [b["label_end"][2], *b["label_end"][:2]]
        b["domains"] = [b["domains"][2], *b["domains"][:2]]
    elif kind == "end":
        o["label_end"] = [[15, 18], [25, 29], [15, 19]]
    elif kind == "schema":
        b["feature_schema"]["feature_names"] = ["different"]
    elif kind == "crossing":
        b["quantiles"][0][0] = [0., 2., 1.]
    elif kind == "missing_row":
        o["keys"] = o["keys"][:2]
    elif kind == "early":
        o["label_ready"][0][0] = 14
    elif kind == "bool":
        o["label_end"] = [[15., 19], [25, 29], [15, 19]]
    elif kind == "unknown":
        o["actual"][1][1] = 0.
    else:
        raw, digest = encoded(o)
        with pytest.raises(ValueError, match="SHA-256"):
            score_context_forecasts({"candidate": encoded(f)}, outcomes=raw+b" ",
                                    outcomes_sha256=digest, score_as_of=26, baseline="candidate")
        return
    with pytest.raises(ValueError):
        score(f, b, o)
