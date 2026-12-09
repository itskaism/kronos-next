#!/usr/bin/env python3
"""Time ``KronosPredictor.forecast`` on a fixed synthetic series.

Usage (offline, on locally cached checkpoints):
  HF_HUB_OFFLINE=1 python scripts/bench_forecast.py --device cuda --cache on --repeats 7
  python scripts/bench_forecast.py --random-init --device cpu --context 64 --horizon 8

The input is ``tests/data/synthetic_financial.py`` (invented bars), so every run sees the same
request. ``--random-init`` builds randomly initialised models with the Kronos-small and
Kronos-Tokenizer-base shapes, which needs no checkpoint; timings then describe the
architecture, not the published weights. Each timed run is a full ``forecast`` call, including
input checks, the checkpoint identity hash and the transfer of the paths to the host; CUDA work is
synchronised before the clock is read.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from functools import wraps
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
# Support direct execution from any working directory, without installation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

import model.kronos as core
from model.kronos import Kronos, KronosPredictor, KronosTokenizer
from tests.data.synthetic_financial import synthetic_bars

# Shapes of the published Kronos-small and Kronos-Tokenizer-base config.json files.
SMALL_SHAPE = dict(s1_bits=10, s2_bits=10, n_layers=8, d_model=512, n_heads=8, ff_dim=1024,
                   ffn_dropout_p=0.25, attn_dropout_p=0.1, resid_dropout_p=0.25,
                   token_dropout_p=0.1, learn_te=True)
TOKENIZER_BASE_SHAPE = dict(d_in=6, d_model=256, n_heads=4, ff_dim=512, n_enc_layers=4,
                            n_dec_layers=4, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                            resid_dropout_p=0.0, s1_bits=10, s2_bits=10, beta=0.05, gamma0=1.0,
                            gamma=1.1, zeta=0.05, group_size=4)


def load_models(args):
    if args.random_init:
        torch.manual_seed(args.init_seed)
        return Kronos(**SMALL_SHAPE), KronosTokenizer(**TOKENIZER_BASE_SHAPE)
    return Kronos.from_pretrained(args.model), KronosTokenizer.from_pretrained(args.tokenizer)


def request(context, horizon):
    bars = synthetic_bars(context + horizon)
    history = bars.iloc[:context]
    frame = history[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    return frame, pd.Series(history["timestamps"]), pd.Series(bars["timestamps"].iloc[context:])


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def stage_profile(predictor, device):
    """Instrument one isolated benchmark request, then restore every method.

CUDA stages synchronize at both boundaries. These diagnostic timings include
instrumentation overhead and are never mixed into the uninstrumented samples.
The sampler patch is process-local, so this harness is for serial benchmarks.
"""
    records = {}
    trunk_calls = 0

    def wrap(function, name):
        @wraps(function)
        def measured(*args, **kwargs):
            nonlocal trunk_calls
            stage = name
            if name in ("trunk_cached", "trunk_oracle"):
                stage = "prefill" if trunk_calls == 0 else "decode"
                trunk_calls += 1
            _sync(device)
            started = time.perf_counter()
            try:
                with torch.profiler.record_function("kronos::" + stage):
                    return function(*args, **kwargs)
            finally:
                _sync(device)
                record = records.setdefault(stage, {"calls": 0, "total_s": 0.0})
                record["calls"] += 1
                record["total_s"] += time.perf_counter() - started
        return measured

    targets = [
        (predictor, "_checkpoint_identity", "checkpoint_hashing"),
        (predictor.tokenizer, "encode", "tokenize"),
        (predictor.tokenizer, "decode", "detokenize"),
        (predictor.model, "decode_s1_cached", "trunk_cached"),
        (predictor.model, "decode_s1_last", "trunk_oracle"),
        (predictor.model, "prepare_s2_cache", "dependency_prefill"),
        (predictor.model, "decode_s2_cached", "dependency_cached"),
        (predictor.model, "decode_s2", "dependency_oracle"),
        (core, "sample_from_logits", "sampling"),
        (core, "enforce_ohlc_invariants", "candle_repair"),
    ]
    with ExitStack() as stack:
        for owner, attribute, name in targets:
            stack.enter_context(patch.object(owner, attribute, wrap(getattr(owner, attribute), name)))
        yield records


def _peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except ImportError:
        return None


def _git_state():
    try:
        root = Path(__file__).resolve().parents[1]
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                  check=True, capture_output=True, text=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                 check=True, capture_output=True, text=True).stdout
        return {"revision": revision, "dirty": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment(device):
    cpu = platform.processor()
    if not cpu and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu or "unknown", "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
            "dtype": "float32", "git": _git_state(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    started = time.perf_counter()
    with redirect_stdout(sys.stderr) if args.json else nullcontext():
        model, tokenizer = load_models(args)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context)
    _sync(args.device)
    load_s = time.perf_counter() - started
    frame, x_timestamp, y_timestamp = request(args.context, args.horizon)
    frames = [frame.copy() for _ in range(args.batch)]
    x_timestamps = [x_timestamp.copy() for _ in range(args.batch)]
    y_timestamps = [y_timestamp.copy() for _ in range(args.batch)]
    options = dict(pred_len=args.horizon, T=args.temperature, top_k=args.top_k, top_p=args.top_p,
                   sample_count=args.samples, verbose=False, seed=args.seed, use_cache=args.cache == "on")
    setup = {"model_load_s": load_s}

    def forecast():
        return predictor.forecast_batch(frames, x_timestamps, y_timestamps, **options)

    seconds = []
    diagnostics = None
    for _ in range(args.warmup):
        forecast()
    _sync(args.device)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    for _ in range(args.repeats):
        _sync(args.device)
        started = time.perf_counter()
        result = forecast()
        _sync(args.device)
        seconds.append(time.perf_counter() - started)
    peak_device = ({"allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                    "reserved_bytes": torch.cuda.max_memory_reserved(args.device)}
                   if torch.device(args.device).type == "cuda" else None)
    peak_rss = _peak_rss_bytes()
    if args.profile or args.trace:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.device(args.device).type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        trace = torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) if args.trace else nullcontext()
        with trace as recorded, stage_profile(predictor, args.device) as stages:
            _sync(args.device)
            started = time.perf_counter()
            forecast()
            _sync(args.device)
            total_s = time.perf_counter() - started
        if args.trace:
            recorded.export_chrome_trace(str(args.trace))
        diagnostics = {"measurement": "one additional synchronized, instrumented request; excluded from latency samples",
                       "total_s": total_s, "stages": stages,
                       "other_s": max(0., total_s - sum(stage["total_s"] for stage in stages.values())),
                       "other_includes": "transfers, allocation, cache copies, de-normalization, validation and harness overhead",
                       "trace": str(args.trace) if args.trace else None}
    return {
        "device": args.device, "weights": "random-init" if args.random_init else "checkpoint",
        "mode": "ordinary", "context": args.context, "horizon": args.horizon, "samples": args.samples,
        "batch": args.batch, "max_context": args.max_context, "temperature": args.temperature,
        "seed": args.seed, "checkpoint_identities": result.metadata["checkpoints"],
        "model_source": None if args.random_init else args.model,
        "tokenizer_source": None if args.random_init else args.tokenizer,
        "cache": args.cache, "top_k": args.top_k, "top_p": args.top_p,
        "threads": torch.get_num_threads(), "repeats": args.repeats, "warmup": args.warmup,
        "median_s": statistics.median(seconds), "min_s": min(seconds),
        "spread_s": max(seconds) - min(seconds), "load_avg_1min": os.getloadavg()[0],
        "p50_s": float(np.quantile(seconds, .5)), "p95_s": float(np.quantile(seconds, .95)),
        "p95_sample_count": len(seconds), "seconds": seconds,
        "forecasts_per_second": args.batch / statistics.median(seconds),
        "paths_per_second": args.batch * args.samples / statistics.median(seconds),
        "torch": torch.__version__, "environment": _environment(args.device), "setup": setup,
        "process_peak_rss_bytes": peak_rss, "peak_device_memory": peak_device,
        "memory_scope": "process lifetime RSS; CUDA allocation peak during timed calls, including resident model/tokenizer",
        "profile": diagnostics,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=1, help="equal-length synthetic series per request")
    parser.add_argument("--profile", action="store_true", help="one additional stage-timed request, separate from latency samples")
    parser.add_argument("--trace", type=Path, help="write a Chrome-format torch profiler trace for the additional request")
    parser.add_argument("--context", type=int, default=400, help="history bars per series")
    parser.add_argument("--horizon", type=int, default=60, help="forecast bars")
    parser.add_argument("--samples", type=int, default=10, help="sample paths per series")
    parser.add_argument("--cache", choices=("on", "off"), default="off", help="use_cache")
    parser.add_argument("--repeats", type=int, default=7, help="timed runs")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs before timing")
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads; 0 keeps the default")
    parser.add_argument("--random-init", action="store_true",
                        help="random weights with the Kronos-small shapes instead of checkpoints")
    parser.add_argument("--init-seed", type=int, default=0, help="seed for --random-init weights")
    parser.add_argument("--model", default="NeoQuasar/Kronos-small")
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup < 0 or args.batch < 1:
        parser.error("--repeats and --batch must be at least 1 and --warmup at least 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    report = run(args)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"{report['device']} {report['weights']} mode={report['mode']} batch={report['batch']} "
              f"context={report['context']} horizon={report['horizon']} "
              f"samples={report['samples']} cache={report['cache']} threads={report['threads']} "
              f"repeats={report['repeats']}: median {report['median_s']:.3f} s, "
              f"min {report['min_s']:.3f} s, spread {report['spread_s']:.3f} s, "
              f"p95 {report['p95_s']:.3f} s from {report['p95_sample_count']} runs, "
              f"load average {report['load_avg_1min']:.2f}")
        if report["profile"] is not None:
            print("Additional instrumented request (excluded from latency samples):")
            for name, stage in report["profile"]["stages"].items():
                print(f"  {name}: {stage['total_s']:.6f} s in {stage['calls']} calls")
            print(f"  other: {report['profile']['other_s']:.6f} s")
    return report


if __name__ == "__main__":
    main()
