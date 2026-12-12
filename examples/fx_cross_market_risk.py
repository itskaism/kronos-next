"""Run the retrospective E2 FX risk study on two local daily reference-price files."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import torch

from kronos_ops.fx_baselines import EVALUATION_SPLITS, run_statistical_baselines, select_statistical_champion
from kronos_ops.fx_evidence import evaluate_e2_evidence
from kronos_ops.fx_panel import FEATURE_CHANNELS, HISTORY, HORIZONS, SPLIT_BOUNDS, load_fx_panel
from kronos_ops.fx_risk import (
    ARM_SPECS, DEFAULT_BATCH_SIZE, DEFAULT_STEPS, GRAD_CLIP, LAYERS, LR, MAX_LOG_RATIO, PATCH,
    QUANTILE_LEVELS, SEEDS, WEIGHT_DECAY, audit_actuals, evaluate_floor_sensitivity, forecast_metrics,
    run_fx_risk_study,
)


def _code_hashes():
    root = Path(__file__).resolve().parents[1]
    modules = ("fx_panel", "fx_baselines", "fx_risk", "fx_evidence", "context_fusion", "context_multitask",
               "representation_views", "representation_audit", "residual_volatility", "paired_evidence",
               "data_contract", "config_hash", "local_io")
    paths = [Path(__file__).resolve(), *(root / "kronos_ops" / f"{name}.py" for name in modules)]
    return {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in paths}


def _baseline_reports(panel, baselines):
    reports = {}
    for name, forecasts in baselines["splits"].items():
        split = panel["splits"][name]
        if forecasts["keys"] != tuple(zip(split["currency"], split["origin"])):
            raise ValueError("statistical forecasts do not match panel keys")
        reports[name] = {model: forecast_metrics(split, {"variance": values})
                         for model, values in forecasts["variance"].items()}
        reports[name]["empirical_quantiles"] = forecast_metrics(split, {"return_quantiles": forecasts["quantiles"]})
        for model in ("downside_const", "downside_vol_quintile"):
            reports[name][model] = forecast_metrics(split, {"event_probability": forecasts[model]})
    return {"zero_shot_eligible": baselines["zero_shot_eligible"], "splits": reports}


def _ledger(panel, baselines, predictions):
    audit = {}
    arrays = {"horizons": np.asarray(HORIZONS), "quantile_levels": np.asarray(QUANTILE_LEVELS)}
    for name in EVALUATION_SPLITS:
        split, base = panel["splits"][name], baselines["splits"][name]
        for field in ("currency", "origin", "label_ends", "variance", "cum_return", "downside"):
            arrays[f"{name}/{field}"] = split[field]
        forecasts = {model: {"variance": v} for model, v in base["variance"].items()}
        forecasts.update(predictions[name])
        for model, pred in forecasts.items():
            for task, values in pred.items():
                arrays[f"{name}/{model}/{task}"] = values
        for field in ("quantiles", "downside_const", "downside_vol_quintile"):
            arrays[f"{name}/{field}"] = base[field]
        if name != "val":
            audit[name.removeprefix("audit_")] = {
                model: {"currencies": split["currency"], "origins": split["origin"],
                        "horizons": HORIZONS, "variance": pred["variance"]}
                for model, pred in forecasts.items()
            }
    return audit, arrays


def _run(args, seeds):
    panel = load_fx_panel(args.fx, args.brent)
    hashes = {k: v["sha256"] for k, v in panel["sources"].items()}
    for key, expected in (("fx", args.expected_fx_sha256), ("brent", args.expected_brent_sha256)):
        if expected is not None and hashes[key] != expected.lower():
            raise ValueError(f"filtered {key} SHA-256 mismatch")
    baselines = run_statistical_baselines(panel)
    champion = select_statistical_champion(baselines, panel)
    eligible = [k for k, ok in baselines["zero_shot_eligible"].items() if ok]
    options = dict(primary_seed_models=tuple(f"attention_seed_{s}" for s in seeds), block_length=66,
                   sensitivity_blocks=(44, 110), bootstrap_resamples=args.bootstrap_resamples,
                   mcs_resamples=args.mcs_resamples, seed=651, mcs_models=(*eligible, *ARM_SPECS))
    metadata = {k: panel[k] for k in ("train_currencies", "transfer_currencies", "variance_floor",
                                      "brent_lag", "max_date", "sources", "split_metadata")}
    metadata.update(split_bounds=SPLIT_BOUNDS, features=FEATURE_CHANNELS, sessions=len(panel["sessions"]))
    for key in ("fx_scaler", "brent_scaler"):
        metadata[key] = {k: v.tolist() for k, v in panel[key].items()}
    protocol = {"id": "E2", "history": HISTORY, "horizons": HORIZONS, "patch": PATCH, "layers": LAYERS,
                "max_log_ratio": MAX_LOG_RATIO, "seeds": seeds, "steps": args.steps, "batch_size": args.batch_size,
                "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "quantile_levels": QUANTILE_LEVELS,
                "max_seconds": args.max_seconds, "primary_candidate": "attention", **options}
    hardware = {"device": args.device, "machine": platform.machine(), "torch_threads": torch.get_num_threads()}
    if args.device == "cuda":
        hardware.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    report = {"protocol": protocol, "code_sha256": _code_hashes(), "input_filtered_sha256": hashes,
              "hardware": hardware, "python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "pandas": pd.__version__, "panel_metadata": metadata,
              "statistical_champion": champion, "baselines_summary": _baseline_reports(panel, baselines),
              "evidence": None, "floor_sensitivity": None, "selection_claim": False, "promotion_authorized": False}
    study = run_fx_risk_study(panel, device=args.device, seeds=seeds, steps=args.steps,
                              batch_size=args.batch_size, max_seconds=args.max_seconds)
    predictions = study.pop("predictions")
    report.update(study)
    if study["status"] != "complete":
        return report
    frozen, arrays = _ledger(panel, baselines, predictions)
    report["evidence"] = evaluate_e2_evidence(audit_actuals(panel), frozen, statistical_champion=champion, **options)
    report["floor_sensitivity"] = evaluate_floor_sensitivity(
        args.fx, args.brent, frozen, champion, expected_hashes=hashes, **options,
    )
    if args.predictions_out:
        with args.predictions_out.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fx", required=True, type=Path)
    parser.add_argument("--brent", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--predictions-out", type=Path)
    parser.add_argument("--max-seconds", type=float, default=600.)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--expected-fx-sha256")
    parser.add_argument("--expected-brent-sha256")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--mcs-resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    paths = [p.resolve() for p in (args.fx, args.brent, args.out, args.predictions_out) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("use separate paths for inputs and outputs")
    try:
        seeds = tuple(int(s) for s in args.seeds.split(","))
        if len(seeds) != 3 or len(set(seeds)) != 3:
            raise ValueError("the evidence gate requires three distinct seeds")
        report = _run(args, seeds)
    except ValueError as exc:
        parser.error(str(exc))
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    outcome = report["evidence"]["decision"] if report["evidence"] else report["reason"]
    print(f"E2 {report['status']}: {outcome}; champion={report['statistical_champion']}; "
          f"neural study={report['elapsed_seconds']:.2f}s", file=sys.stderr)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
