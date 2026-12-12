"""Replay E3 from local five-minute OHLCV files, without downloading data or checkpoints."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from kronos_ops.intraday_rv_panel import ALL_INSTRUMENTS, HORIZONS, UNSEEN_CLASS_INSTRUMENTS, load_intraday_rv_panel
from kronos_ops.intraday_rv_study import DEFAULT_BATCH_SIZE, DEFAULT_STEPS, run_intraday_rv_study


def _git_head():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True, capture_output=True)
    except FileNotFoundError:
        return None
    return head.stdout.strip() if head.returncode == 0 else None


def _run(args):
    started = perf_counter()
    panel = load_intraday_rv_panel(args.data_dir, expected_manifest_sha256=args.expected_manifest_sha256,
                                   horizons=args.horizons)
    loading = perf_counter() - started
    report, arrays = run_intraday_rv_study(panel, device=args.device, steps=args.steps, batch_size=args.batch_size,
                                          max_seconds=args.max_seconds, bootstrap_resamples=args.bootstrap_resamples,
                                          mcs_resamples=args.mcs_resamples)
    report["timings"]["load_panel"] = loading
    report["git_commit"] = _git_head()
    report["code_sha256"]["examples/intraday_rv_scale_free.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    report["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                             "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                             "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None}
    if arrays and args.predictions_out is not None:
        with args.predictions_out.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--predictions-out", type=Path)
    parser.add_argument("--max-seconds", type=float, default=300.)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--mcs-resamples", type=int, default=5000)
    parser.add_argument("--horizons", type=int, choices=HORIZONS, nargs="+", default=HORIZONS)
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if 1 not in args.horizons or len(set(args.horizons)) != len(args.horizons):
        parser.error("use distinct horizons including 1")
    sources = (*ALL_INSTRUMENTS, *(s + "_native247" for s in UNSEEN_CLASS_INSTRUMENTS))
    inputs = {(args.data_dir / (s + suffix)).resolve() for s in sources for suffix in (".csv", ".csv.gz")}
    inputs.add((args.data_dir / "manifest.json").resolve())
    outputs = [p.resolve() for p in (args.out, args.predictions_out) if p is not None]
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        parser.error("use separate paths for inputs and outputs")
    try:
        report = _run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    outcome = report["evidence"]["decision"] if report["evidence"] else report["reason"]
    print(f"E3 {report['status']}: {outcome}; study={report['elapsed_seconds']:.2f}s", file=sys.stderr)
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
