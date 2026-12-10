"""Score frozen model-neutral return quantiles against separately delivered outcomes."""
from __future__ import annotations

import json
import re

import numpy as np

from .context_snapshot import SNAPSHOT_LIMIT, _array, _decode, _names, context_keys


COHORT_FIELDS = ("input_snapshot_sha256", "feature_schema", "keys", "domains", "label_end", "levels")
FORECAST_FIELDS = {"schema_version", "kind", "model_sha256", "quantiles", "runtime",
                   "research_use_only", "promotion_authorized", *COHORT_FIELDS}
OUTCOME_FIELDS = {"schema_version", "input_snapshot_sha256", "keys", "label_end", "label_ready", "actual"}


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("require lowercase SHA-256 identity")


def _forecast(raw, digest):
    row, _ = _decode(raw, digest, SNAPSHOT_LIMIT)
    if (set(row) != FORECAST_FIELDS or type(row["schema_version"]) is not int or row["schema_version"] != 1
            or row["kind"] != "context_return_forecast" or row["research_use_only"] is not True
            or row["promotion_authorized"] is not False or row["levels"] != [.1, .5, .9]
            or not isinstance(row["runtime"], dict)):
        raise ValueError("invalid frozen return forecast receipt")
    for key in ("input_snapshot_sha256", "model_sha256"):
        _digest(row[key])
    keys = row["keys"]
    if not isinstance(keys, list) or not keys or any(not isinstance(k, list) or len(k) != 2 for k in keys):
        raise ValueError("invalid forecast origin keys")
    instrument = [k[0] for k in keys]
    origin = _array([k[1] for k in keys], "clock")
    end = _array(row["label_end"], "clock")
    domains = _names(row["domains"], len(keys))
    context_keys(instrument, domains, origin, end)
    schema = row["feature_schema"]
    if (not isinstance(schema, dict) or set(schema) != {"kind", "stream_ids", "feature_names", "horizon_ids", "auxiliary_names"}
            or schema["kind"] not in ("market", "synthetic")):
        raise ValueError("invalid declared feature schema")
    for field in ("stream_ids", "feature_names", "horizon_ids", "auxiliary_names"):
        names = _names(schema[field], end.shape[1] if field == "horizon_ids" else None, unique=True)
        if not names and field != "auxiliary_names":
            raise ValueError("empty feature identifiers")
    q = _array(row["quantiles"], "numeric")
    if q.shape != (*end.shape, 3) or not np.isfinite(q).all() or (q[..., 1:] < q[..., :-1]).any():
        raise ValueError("invalid or crossing forecast quantiles")
    return row, end, q


def _same(left, right, fields):
    return all(json.dumps(left[k], sort_keys=True) == json.dumps(right[k], sort_keys=True) for k in fields)


def _outcomes(raw, digest, reference, end, score_as_of):
    row, _ = _decode(raw, digest, SNAPSHOT_LIMIT)
    if (set(row) != OUTCOME_FIELDS or type(row["schema_version"]) is not int or row["schema_version"] != 1
            or not _same(row, reference, ("input_snapshot_sha256", "keys", "label_end"))):
        raise ValueError("outcome cohort must exactly match frozen forecast")
    actual = _array(row["actual"], "numeric")
    ready = np.asarray(row["label_ready"], dtype=object)
    if actual.shape != end.shape or ready.shape != end.shape:
        raise ValueError("outcome arrays do not match planned horizons")
    if any(v is not None and (type(v) is not int or not -2**63 <= v < 2**63) for v in ready.flat):
        raise ValueError("delivery clocks must be integer UTC seconds or null")
    known = np.array([v is not None for v in ready.flat], dtype=bool).reshape(ready.shape)
    clocks = np.array([0 if v is None else v for v in ready.flat], dtype=np.int64).reshape(ready.shape)
    if not np.array_equal(known, np.isfinite(actual)) or (clocks[known] < end[known]).any():
        raise ValueError("outcomes need aligned delivery clocks at or after target end")
    return actual, known, known & (clocks <= score_as_of)


def _nullable(values, eligible):
    return [[float(v) if ok else None for v, ok in zip(row, seen)] for row, seen in zip(values, eligible)]


def _summary(values, eligible):
    result = []
    for j in range(eligible.shape[1]):
        selected = values[:, j][eligible[:, j]]
        if not len(selected):
            result.append(None)
        else:
            scale = float(np.max(np.abs(selected)))
            result.append(float((selected / scale).mean() * scale) if scale else 0.)
    return result


def score_context_forecasts(forecasts, *, outcomes, outcomes_sha256, score_as_of, baseline):
    """Exact-byte paired scoring; no model fitting, selection or silent intersection.

    forecasts maps a name to (receipt bytes, expected SHA-256). Outcomes
    contain all planned keys/horizons in the same order, including nulls.
    Only delivered labels are scored; late/missing cells stay in the report.
    The caller must independently establish that forecasts were issued before
    outcomes, that target semantics match and that timestamps are authentic.
    """
    if (not isinstance(forecasts, dict) or not 1 <= len(forecasts) <= 16 or not isinstance(baseline, str) or baseline not in forecasts
            or any(not isinstance(k, str) or not k.strip() for k in forecasts)
            or type(score_as_of) is not int or not -2**63 <= score_as_of < 2**63):
        raise ValueError("require named forecast receipts, baseline and scoring cutoff")
    reference, end, actual, known, eligible = None, None, None, None, None
    reports = {}
    for name, record in forecasts.items():
        if not isinstance(record, tuple) or len(record) != 2:
            raise ValueError("forecast must be a byte/digest pair")
        row, candidate_end, q = _forecast(*record)
        if reference is None:
            reference, end = row, candidate_end
            if end.size * len(forecasts) > 1_000_000:
                raise ValueError("paired score budget exceeded")
            actual, known, eligible = _outcomes(outcomes, outcomes_sha256, reference, end, score_as_of)
        elif not _same(row, reference, COHORT_FIELDS):
            raise ValueError("candidate forecast cohort mismatch")
        loss, covered, width = (np.zeros(end.shape, dtype=float) for _ in range(3))
        with np.errstate(over="ignore", invalid="ignore"):
            error = actual[eligible, None] - q[eligible]
            levels = np.array(row["levels"])
            loss[eligible] = np.maximum(levels * error, (levels - 1) * error).mean(axis=1)
            covered[eligible] = (actual[eligible] >= q[..., 0][eligible]) & (actual[eligible] <= q[..., -1][eligible])
            width[eligible] = q[..., -1][eligible] - q[..., 0][eligible]
        if not np.isfinite(loss).all() or not np.isfinite(width).all():
            raise ValueError("nonfinite frozen forecast score")
        domains = np.array(row["domains"])
        reports[name] = {"forecast_sha256": record[1], "model_sha256": row["model_sha256"],
                         "pinball_by_origin": _nullable(loss, eligible), "coverage_by_origin": _nullable(covered, eligible),
                         "width_by_origin": _nullable(width, eligible), "mean_pinball": _summary(loss, eligible),
                         "coverage": _summary(covered, eligible), "mean_width": _summary(width, eligible),
                         "mean_pinball_by_domain": {kind: _summary(loss, eligible & (domains == kind)[:, None])
                                                    for kind in sorted(set(row["domains"]))}}
    base = reports[baseline]["mean_pinball"]
    for report in reports.values():
        difference = [v - b if v is not None else None for v, b in zip(report["mean_pinball"], base)]
        if any(v is not None and not np.isfinite(v) for v in difference):
            raise ValueError("nonfinite paired difference")
        report["difference_vs_baseline"] = difference
    return {"schema_version": 1, **{k: reference[k] for k in COHORT_FIELDS},
            "outcomes_sha256": outcomes_sha256, "score_as_of": score_as_of, "baseline": baseline,
            "scored_mask": eligible.tolist(), "known_mask": known.tolist(),
            "actual": _nullable(actual, eligible), "scored_counts": eligible.sum(axis=0).tolist(),
            "missing_counts": (~known).sum(axis=0).tolist(), "late_counts": (known & ~eligible).sum(axis=0).tolist(),
            "scores": reports, "selection_claim": False, "promotion_authorized": False}
