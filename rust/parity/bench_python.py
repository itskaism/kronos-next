"""Time ``KronosPredictor.forecast`` with the request that ``kronos-rs bench`` times.

Usage, from the repository root::

    HF_HUB_OFFLINE=1 .venv/bin/python rust/parity/bench_python.py --device cuda:0

Defaults: Kronos-small and Kronos-Tokenizer-base, the first 400 of the synthetic bars as history and
the next 60 timestamps as the horizon, 10 sample paths, T=1.0, top_k=0, top_p=0.9, seed 7,
max_context 512, no KV cache. The checkpoint identity is pinned once before timing, so the per-call
weight hash of ``forecast`` is not timed (the Rust engine computes none). Prints one JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from parity_common import MODEL_REPO, TOKENIZER_REPO, load_models, resolve_checkpoint, synthetic_bars

from model import KronosPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--history-rows", type=int, default=400)
    parser.add_argument("--pred-len", type=int, default=60)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model-dir")
    parser.add_argument("--tokenizer-dir")
    args = parser.parse_args()

    model_ckpt = resolve_checkpoint(MODEL_REPO, args.model_dir)
    tokenizer_ckpt = resolve_checkpoint(TOKENIZER_REPO, args.tokenizer_dir)
    model, tokenizer = load_models(model_ckpt["dir"], tokenizer_ckpt["dir"])
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context)
    predictor.pin_checkpoint_identity()

    bars = synthetic_bars(args.history_rows + args.pred_len)
    history = bars.iloc[:args.history_rows]
    future = bars["timestamps"].iloc[args.history_rows:args.history_rows + args.pred_len]
    columns = ["open", "high", "low", "close", "volume", "amount"]
    cuda = torch.device(args.device).type == "cuda"

    def once() -> float:
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        predictor.forecast(history[columns], history["timestamps"], future, args.pred_len,
                           T=args.temperature, top_k=args.top_k, top_p=args.top_p,
                           sample_count=args.samples, verbose=False, seed=args.seed,
                           use_cache=args.use_cache)
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter() - started

    load_before = " ".join(f"{v:.2f}" for v in os.getloadavg())
    for _ in range(args.warmup):
        once()
    times = [once() for _ in range(args.reps)]
    load_after = " ".join(f"{v:.2f}" for v in os.getloadavg())
    print(json.dumps({
        "engine": f"KronosPredictor.forecast (Python, torch {torch.__version__})",
        "device": args.device, "torch_threads": torch.get_num_threads(),
        "history": args.history_rows, "pred_len": args.pred_len, "samples": args.samples,
        "T": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
        "max_context": args.max_context, "use_cache": args.use_cache,
        "warmup": args.warmup, "reps": args.reps, "times_s": [round(t, 4) for t in times],
        "median_s": round(statistics.median(times), 4), "min_s": round(min(times), 4),
        "max_s": round(max(times), 4), "loadavg_before": load_before, "loadavg_after": load_after,
    }))


if __name__ == "__main__":
    main()
