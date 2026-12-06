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
import json
import os
from pathlib import Path
import statistics
import sys
import time

# Support direct execution from any working directory, without installation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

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


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tokenizer = load_models(args)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context)
    frame, x_timestamp, y_timestamp = request(args.context, args.horizon)
    options = dict(pred_len=args.horizon, T=args.temperature, top_k=args.top_k, top_p=args.top_p,
                   sample_count=args.samples, verbose=False, seed=args.seed, use_cache=args.cache == "on")
    seconds = []
    for index in range(args.warmup + args.repeats):
        _sync(args.device)
        started = time.perf_counter()
        predictor.forecast(frame, x_timestamp, y_timestamp, **options)
        _sync(args.device)
        if index >= args.warmup:
            seconds.append(time.perf_counter() - started)
    return {
        "device": args.device, "weights": "random-init" if args.random_init else "checkpoint",
        "context": args.context, "horizon": args.horizon, "samples": args.samples,
        "cache": args.cache, "top_k": args.top_k, "top_p": args.top_p,
        "threads": torch.get_num_threads(), "repeats": args.repeats, "warmup": args.warmup,
        "median_s": statistics.median(seconds), "min_s": min(seconds),
        "spread_s": max(seconds) - min(seconds), "load_avg_1min": os.getloadavg()[0],
        "torch": torch.__version__,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats must be at least 1 and --warmup at least 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    report = run(args)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"{report['device']} {report['weights']} context={report['context']} horizon={report['horizon']} "
              f"samples={report['samples']} cache={report['cache']} threads={report['threads']} "
              f"repeats={report['repeats']}: median {report['median_s']:.3f} s, "
              f"min {report['min_s']:.3f} s, spread {report['spread_s']:.3f} s, "
              f"load average {report['load_avg_1min']:.2f}")
    return report


if __name__ == "__main__":
    main()
