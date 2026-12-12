"""E1: audit frozen Kronos stages on two previously studied weekly reference series."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
from platform import python_version
import sys

import numpy as np
import pandas as pd
import torch

from examples.frozen_pilot import ROOT, SEED, SOURCES, WINDOW, digest, load_marks, windows
from kronos_ops.checkpoint_manifest import validate_checkpoint_manifest
from kronos_ops.representation_audit import (
    ProbeDesign, effective_rank, evaluate_mechanism_gates, extract_kronos_representations,
    reconstruction_diagnostics,
)
from model import Kronos, KronosPredictor, KronosTokenizer


MANIFESTS = {"mini": "checkpoint-manifest-mini.json", "small": "checkpoint-manifest.json",
             "base": "checkpoint-manifest-base.json"}
PARTITIONS = {"train": (2011, 2019), "val": (2020, 2022), "audit": (2023, 2025)}
HAR_COLUMNS = ["log_v", "mean_log_v_4w", "mean_log_v_16w", "log_range", "return_1w", "return_4w", "return_16w"]


def weekly_cohort(marks):
    """Align t's 32 completed weeks with the next Friday label, excluding incomplete targets."""
    marks = marks.loc["2010-01-01":"2025-12-31"]
    times, prices, values, ends = windows(marks)
    counts = marks.resample("W-FRI").count()
    changes = np.log(marks).groupby(pd.Grouper(freq="W-FRI")).diff()
    variance = changes.pow(2).resample("W-FRI").sum()
    variance = variance.where((counts >= 3) & (variance > 0))
    log_v = np.log(variance)
    ewma = variance.ewm(alpha=.06, adjust=False, ignore_na=True).mean().to_numpy()
    log_v16 = log_v.rolling(16).mean().to_numpy()
    complete = np.zeros(len(times), dtype=bool)
    complete[ends + 1] = True
    eligible = complete & np.isfinite(variance.to_numpy())
    eligible[1:] &= np.isfinite(log_v16[:-1])
    groups, exclusions = {}, {}
    for split, (start, stop) in PARTITIONS.items():
        period = (times.year >= start) & (times.year <= stop)
        too_few = period & (counts.to_numpy() < 3)
        nonpositive = period & ~too_few & variance.isna().to_numpy()
        groups[split] = np.flatnonzero(period & eligible)
        exclusions[split] = {"fewer_than_three_marks": int(too_few.sum()),
                             "nonpositive_variance": int(nonpositive.sum()),
                             "incomplete_history": int((period & ~too_few & ~nonpositive & ~eligible).sum()),
                             "purged_boundary": 0}
        if not len(groups[split]):
            raise ValueError(f"no eligible {split} targets")
    for earlier, later in (("train", "val"), ("val", "audit")):
        overlap = groups[earlier] >= groups[later][0] - 1
        exclusions[earlier]["purged_boundary"] = int(overlap.sum())
        groups[earlier] = groups[earlier][~overlap]
        if not len(groups[earlier]):
            raise ValueError(f"no {earlier} targets after boundary purge")
    target = np.concatenate(list(groups.values()))
    t = target - 1
    ix = t[:, None] + np.arange(1 - WINDOW, 1)
    close = prices[:, 3]
    history = close[ix]
    mean = history.mean(axis=1)
    base = np.column_stack((log_v.to_numpy()[t], log_v.rolling(4).mean().to_numpy()[t], log_v16[t],
                            np.log(prices[t, 1] / prices[t, 2]),
                            *(np.log(close[t] / close[t - k]) for k in (1, 4, 16))))
    returns = np.log(close[target] / prices[target, 0])
    targets = {"log_variance": log_v.to_numpy()[target],
               "log_range": np.maximum(np.log(prices[target, 1] / prices[target, 2]), 1e-12),
               "log_return": returns, "downside_event": (returns < -1.645 * np.sqrt(ewma[t])).astype(float)}
    return {"origins": times[t], "label_ends": times[target], "windows": values[ix],
            "timestamps": times.to_numpy()[ix], "har": base,
            "scale": np.column_stack((mean, history.std(axis=1) / mean)), "targets": targets,
            "masks": {k: np.isin(target, rows) for k, rows in groups.items()}, "excluded": exclusions}


def load_pair(name, device):
    from huggingface_hub import snapshot_download

    path = ROOT / "evidence" / MANIFESTS[name]
    manifest = validate_checkpoint_manifest(json.loads(path.read_text()))
    modules = []
    expected = (f"NeoQuasar/Kronos-{name}", "NeoQuasar/Kronos-Tokenizer-" + ("2k" if name == "mini" else "base"))
    for art, repo, cls in zip(manifest["artifacts"], expected, (Kronos, KronosTokenizer), strict=True):
        if art["repo_id"] != repo:
            raise ValueError(f"expected {repo} in {path.name}")
        folder = Path(snapshot_download(repo, revision=art["revision"], local_files_only=True))
        hashes = {f["path"]: f["sha256"] for f in art["files"]}
        for filename in ("config.json", "model.safetensors"):
            if digest(folder / filename) != hashes.get(filename):
                raise ValueError(f"mismatched checkpoint bytes: {repo}/{filename}")
        # The Hub mixin prints local weight-loading notices to stdout, which carries JSON.
        with redirect_stdout(sys.stderr):
            modules.append(cls.from_pretrained(str(folder), strict=True).eval())
    return KronosPredictor(*modules, device=device, max_context=WINDOW)


def _probe(cohort, representation=None, *, with_scale=False, shuffled=False, max_pca_dim=16):
    train, val, audit = (cohort["masks"][key] for key in PARTITIONS)
    base = cohort["har"]
    if with_scale:
        base = np.column_stack((base, cohort["scale"]))
    stage = (None,) * 3 if representation is None else (representation[m] for m in (train, val, audit))
    design = ProbeDesign(*stage, base_train=base[train], base_val=base[val], base_test=base[audit],
                         max_pca_dim=max_pca_dim)
    order = np.flatnonzero(train)
    if shuffled:
        order = np.random.default_rng(SEED).permutation(order)
    report = {"pca_explained_variance_ratio": design.pca_ratio, "targets": {}}
    if representation is not None:
        report["training_rank"] = effective_rank(representation[train])
    for kind, y in cohort["targets"].items():
        fit = design.fit_eval(y[order], y[val], y[audit], target_kind=kind)
        report["targets"][kind] = {"val": fit["val"], "audit": fit["test"], "iterations": fit["iterations"]}
    return report


def _extract(predictor, cohort, mode="real"):
    return extract_kronos_representations(predictor, cohort["windows"], cohort["timestamps"],
                                          absent_channels=("volume", "amount"), stamp_mode=mode)


def _small_controls(predictor, cohort, stages):
    last = f"block_{predictor.model.n_layers - 1}"
    frozen = stages[last]
    controls = {"har_plus_scale": _probe(cohort, with_scale=True),
                "small_plus_scale": _probe(cohort, frozen, with_scale=True),
                "shuffled_labels": _probe(cohort, frozen, shuffled=True),
                "full_dim": _probe(cohort, frozen, max_pca_dim=frozen.shape[1])}
    for mode in ("none", "shifted_13w"):
        controls[mode] = _probe(cohort, _extract(predictor, cohort, mode)["stages"][last])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = Kronos(**predictor.model.checkpoint_config()).eval()
    random = KronosPredictor(model, predictor.tokenizer, device=predictor.device, max_context=WINDOW)
    controls["random_frozen"] = _probe(cohort, _extract(random, cohort)["stages"][last])
    return controls


def _gate_record(report):
    score = report["targets"]["log_variance"]
    record = {split: score[split]["losses"]["qlike"] for split in ("val", "audit")}
    if "training_rank" in report:
        record["effective_rank"] = report["training_rank"]["effective_rank"]
    return record


def _dates(index):
    return [stamp.date().isoformat() for stamp in index]


def audit_cohorts(cohorts, device):
    domains, gate_records, origins, label_ends = {}, {}, {}, {}
    for name, data in cohorts.items():
        masks = data["masks"]
        origins[name] = {k: data["origins"][m] for k, m in masks.items()}
        label_ends[name] = {k: data["label_ends"][m] for k, m in masks.items()}
        har = _probe(data)
        domains[name] = {"partitions": {k: {"rows": int(m.sum()), "origins": _dates(origins[name][k]),
                         "label_ends": _dates(label_ends[name][k]), "excluded": data["excluded"][k],
                         "targets": {t: y[m] for t, y in data["targets"].items()}} for k, m in masks.items()},
                         "har": har, "pairs": {}}
        gate_records[name] = {"har": _gate_record(har), "pairs": {}}
    small_tokens = {}
    for pair in MANIFESTS:
        predictor = load_pair(pair, device)
        for name, data in cohorts.items():
            result = _extract(predictor, data)
            ids = (result["s1_ids"], result["s2_ids"])
            if pair == "small":
                small_tokens[name] = ids
                domains[name]["controls"] = _small_controls(predictor, data, result["stages"])
            if pair == "base":
                if not all(np.array_equal(a, b) for a, b in zip(ids, small_tokens[name])):
                    raise ValueError(f"{name}: Small and Base disagree on shared tokenizer IDs")
                domains[name]["shared_tokenizer_ids_identical"] = True
            train = data["masks"]["train"]
            diagnostics = {key: reconstruction_diagnostics(data["windows"], result[f"{key}_windows"], train)
                           for key in ("decoded", "repaired")}
            stages = {stage: _probe(data, x) for stage, x in result["stages"].items()}
            domains[name]["pairs"][pair] = {"stages": stages, "codebook": result["codebook"],
                "token_sha256": [hashlib.sha256(x.astype("<i8", copy=False).tobytes()).hexdigest() for x in ids],
                "reconstruction": diagnostics}
            gate_records[name]["pairs"][pair] = {k: _gate_record(v) for k, v in stages.items()}
            del result
        del predictor
    gates = evaluate_mechanism_gates(gate_records, origins=origins, label_ends=label_ends, seed=SEED)
    return {"domains": domains, "gates": gates, "selection_claim": False, "promotion_authorized": False}


def _json_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported JSON value: {type(value)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eurusd", type=Path, required=True, help="P1 fx.csv (Euro series: EUR per USD)")
    parser.add_argument("--brent", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, help="new JSON file; defaults to stdout")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    if args.out and args.out.exists():
        parser.error("output already exists")
    paths = {"eurusd": args.eurusd, "brent": args.brent}
    cohorts = {name: weekly_cohort(load_marks(path, name)) for name, path in paths.items()}
    files = ["examples/weekly_representation_audit.py", "examples/frozen_pilot.py", "model/kronos.py",
             "model/module.py", "kronos_ops/representation_audit.py", "kronos_ops/paired_evidence.py",
             *(f"evidence/{filename}" for filename in MANIFESTS.values())]
    report = {"protocol": "E1", "seed": SEED, "device": args.device, "window": WINDOW,
              "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
              "python": python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
              "pandas": pd.__version__, "source_sha256": {name: SOURCES[name][0] for name in paths},
              "code_and_manifest_sha256": {f: digest(ROOT / f) for f in files},
              "data": "Weekly reference aggregates, not tradable OHLC. fx.csv stores EUR per USD (local currency per USD).",
              "scope": "2010-01-01 through 2025-12-31. 2026 sealed. 2023–2025 is a consumed descriptive audit cohort.",
              "har_columns": HAR_COLUMNS, "scale_columns": ["window_mean_close", "window_std_close_over_mean"],
              "controls_reference": "Small last pre-RMSNorm block with HAR and PCA-16",
              "bootstrap": {"block_length": 8, "resamples": 2000, "seed": SEED},
              **audit_cohorts(cohorts, args.device)}
    if args.out:
        with args.out.open("x") as stream:
            json.dump(report, stream, default=_json_array, allow_nan=False)
            stream.write("\n")
    else:
        json.dump(report, sys.stdout, default=_json_array, allow_nan=False)
        print()
    print("E1 validation winner:", report["gates"]["winner"], file=sys.stderr)
    for pair, result in report["gates"]["pairs"].items():
        print(pair, "BSQ bottleneck:", result["bsq_bottleneck"], "layer collapse:", result["layer_collapse"],
              file=sys.stderr)


if __name__ == "__main__":
    main()
