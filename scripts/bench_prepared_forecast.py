#!/usr/bin/env python3
"""Measure ordinary/pinned/prepared draws against a specified local source checkout.

Use the same script, checkpoint directories and arguments for each checkout.
The synthetic history is a timing/parity input, not a forecast-quality dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("ordinary", "pinned", "prepared"), required=True)
    parser.add_argument("--cache", choices=("on", "off"), required=True)
    parser.add_argument("--context", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.context, args.horizon, args.samples, args.max_context, args.threads, args.repeats) < 1 or args.warmup < 0:
        parser.error("workload, thread and repeat counts must be positive; warmup may be zero")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.source_root.resolve(strict=True)
    sys.path.insert(0, str(root))
    import pandas as pd
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer
    from tests.data.synthetic_financial import FEATURE_NAMES, synthetic_bars

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    model = Kronos.from_pretrained(args.model.resolve(strict=True))
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer.resolve(strict=True))
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=args.max_context)
    load_s = time.perf_counter() - started
    use_cache = args.cache == "on"
    sampling = {"sample_count": args.samples, "seed": args.seed, "T": 1., "top_k": 0, "top_p": .9,
                "verbose": False}

    def request(history, horizon):
        bars = synthetic_bars(history + horizon)
        return (bars[FEATURE_NAMES].iloc[:history].copy(), pd.Series(bars["timestamps"].iloc[:history]),
                pd.Series(bars["timestamps"].iloc[history:]), horizon)

    def fingerprint(result):
        return {"raw_paths_sha256": hashlib.sha256(result.raw_paths.tobytes()).hexdigest(),
                "raw_shape": list(result.raw_paths.shape), "raw_dtype": str(result.raw_paths.dtype),
                "receipt_sha256": hashlib.sha256(json.dumps(result.to_dict(), sort_keys=True,
                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()}

    setup_s = 0.
    if args.mode == "pinned":
        started = time.perf_counter()
        predictor.pin_checkpoint_identity()
        setup_s = time.perf_counter() - started
    inputs = request(args.context, args.horizon)
    prepared = None
    if args.mode == "prepared":
        started = time.perf_counter()
        prepared = predictor.prepare(*inputs, use_cache=use_cache)
        setup_s = time.perf_counter() - started

    def forecast():
        if prepared is not None:
            return prepared.forecast(**sampling)
        return predictor.forecast(*inputs, use_cache=use_cache, **sampling)

    try:
        for _ in range(args.warmup):
            forecast()
        seconds = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            result = forecast()
            seconds.append(time.perf_counter() - started)
        measured_paths = fingerprint(result)
        checkpoints = result.metadata["checkpoints"]
    finally:
        if prepared is not None:
            prepared.close()

    parity = []
    # Cover short context, a window that slides, and truncation of a longer history.
    for history in (12, max(1, args.max_context - 2), args.max_context + 4):
        parity_inputs = request(history, 4)
        context = predictor.prepare(*parity_inputs, use_cache=use_cache) if args.mode == "prepared" else None
        try:
            for seed in (7, 19):
                options = {**sampling, "seed": seed}
                result = (context.forecast(**options) if context is not None else
                          predictor.forecast(*parity_inputs, use_cache=use_cache, **options))
                parity.append({"context": history, "horizon": 4, "seed": seed, **fingerprint(result)})
        finally:
            if context is not None:
                context.close()

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True).stdout
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    report = {"schema_version": 1, "mode": args.mode, "cache": args.cache,
              "device": "cpu", "dtype": "float32", "threads": args.threads,
              "context": args.context, "horizon": args.horizon, "samples": args.samples,
              "max_context": args.max_context, "sampling": sampling,
              "warmup": args.warmup, "repeats": args.repeats, "seconds": seconds,
              "median_s": statistics.median(seconds), "model_load_s": load_s,
              "one_time_setup_s": setup_s, "measured_paths": measured_paths,
              "parity": parity, "checkpoints": checkpoints,
              "python": platform.python_version(), "torch": torch.__version__, "cpu": cpu,
              "platform": platform.platform(), "load_average_1min": os.getloadavg()[0],
              "source_revision": git, "source_dirty": bool(dirty),
              "model_source_sha256": hashlib.sha256((root / "model/kronos.py").read_bytes()).hexdigest(),
              "scope": "Full CPU draw including path transfer/metadata; model load and one-time setup separately recorded.",
              "limitations": ["Shared host; no CPU affinity or GPU measurement.",
                              "Synthetic history and real local checkpoint weights; no predictive-quality claim."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"mode": args.mode, "cache": args.cache, "median_s": report["median_s"],
                      "one_time_setup_s": setup_s, "output": str(args.output)}, sort_keys=True))
    return report


if __name__ == "__main__":
    main()
