"""Replay E4 risk and alpha from local, manifest-bound five-minute and settlement data."""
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

from kronos_ops.non_ohlc_panel import CRYPTO_INSTRUMENTS, load_non_ohlc_panel
from kronos_ops.non_ohlc_study import run_non_ohlc_study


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
    panel = load_non_ohlc_panel(args.data_dir, expected_manifest_sha256=args.expected_manifest_sha256)
    loading = perf_counter() - started
    report, arrays = run_non_ohlc_study(
        panel, device=args.device, steps=args.steps, batch_size=args.batch_size, max_seconds=args.max_seconds,
        bootstrap_resamples=args.bootstrap_resamples, mcs_resamples=args.mcs_resamples,
        shuffle_permutations=args.shuffle_permutations,
    )
    report["timings"]["load_panel"] = loading
    report["git_commit"] = _git_head()
    report["code_sha256"]["examples/e4_non_ohlc_study.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    report["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                             "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                             "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None}
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if arrays and args.predictions_out is not None:
        with args.predictions_out.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--predictions-out", type=Path)
    parser.add_argument("--max-seconds", type=float, default=600.0)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--mcs-resamples", type=int, default=5000)
    parser.add_argument("--shuffle-permutations", type=int, default=999)
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    sources = ["xauusd_5m", *(f"crypto/{symbol}_{kind}" for symbol in CRYPTO_INSTRUMENTS
                              for kind in ("perp_5m", "spot_5m", "funding", "metrics_daily"))]
    inputs = {(args.data_dir / (s + suffix)).resolve() for s in sources for suffix in (".csv", ".csv.gz")}
    inputs.add((args.data_dir / "manifest.json").resolve())
    outputs = [p.resolve() for p in (args.out, args.predictions_out) if p is not None]
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        parser.error("use separate paths for inputs and outputs")
    try:
        report = _run(args)
    except (OSError, ValueError, FloatingPointError) as error:
        parser.error(str(error))
    complete = report["status"] == "COMPLETE"
    risk = report["risk"]["decision"] if complete else report["status"]
    alpha = report["alpha"]["decision"] if complete else report["status"]
    print(f"E4-Risk: {risk}; E4-Alpha: {alpha}; study={report['elapsed_seconds']:.2f}s", file=sys.stderr)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
