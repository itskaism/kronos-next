"""Run a Kronos-small forecast on an already provisioned NVIDIA GPU."""

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kronos_next import Kronos, KronosPredictor, KronosTokenizer
from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS
from kronos_ops.data_contract import load_market_csv, parse_research_timestamps, require_same_clock

_MODEL = "NeoQuasar/Kronos-small"
_TOKENIZER = "NeoQuasar/Kronos-Tokenizer-base"
_CONTEXT = 512
_OHLC = ("open", "high", "low", "close")


def _demo_bars():
    hours = np.arange(48)
    close = 100 + hours / 20 + np.sin(hours / 4)
    return pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=len(hours), freq="h", tz="UTC"),
        "open": close - 0.2, "high": close + 0.5, "low": close - 0.5, "close": close,
    })


def _inputs(args):
    if args.csv is not None and args.future is None and args.freq is None:
        raise ValueError("use --freq for fixed intervals or --future for your market calendar")
    if args.future is not None and args.steps is not None:
        raise ValueError("--future supplies the horizon; omit --steps")
    frame = _demo_bars() if args.csv is None else load_market_csv(args.csv)[0]
    history = parse_research_timestamps(frame["timestamps"].iloc[-_CONTEXT:])
    if args.future is not None:
        schedule = pd.read_csv(args.future, usecols=["timestamps"], nrows=_CONTEXT + 1)
        future = parse_research_timestamps(schedule["timestamps"])
        if not 1 <= len(future) <= _CONTEXT:
            raise ValueError(f"--future must contain 1 to {_CONTEXT} timestamps")
        require_same_clock(history, future)
        if not future.is_monotonic_increasing or not future.is_unique or future[0] <= history[-1]:
            raise ValueError("future timestamps must be unique, increasing and after the history")
    else:
        steps = 6 if args.steps is None else args.steps
        if not 1 <= steps <= _CONTEXT:
            raise ValueError(f"--steps must be between 1 and {_CONTEXT}")
        freq = pd.Timedelta(args.freq if args.freq is not None else "1h")
        if pd.isna(freq) or freq <= pd.Timedelta(0):
            raise ValueError("--freq must be a positive fixed interval, such as 1h")
        future = pd.date_range(history[-1] + freq, periods=steps, freq=freq)
    columns = [*_OHLC, *(c for c in ("volume", "amount") if c in frame)]
    bars = frame.iloc[-_CONTEXT:].reindex(columns=[*_OHLC, "volume", "amount"], fill_value=0.)
    return bars, history, future, columns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="history CSV with timestamps, open, high, low, close; default: synthetic demo")
    parser.add_argument("--backend", choices=("torch", "native"), default="torch",
                        help="forecast engine; native requires the matching optional Rust wheel")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--freq", help="fixed interval between forecast bars, e.g. 1h (no market calendar)")
    schedule.add_argument("--future", type=Path, help="CSV of actual future session timestamps in a timestamps column")
    parser.add_argument("--steps", type=int, help="number of fixed-interval bars (default: 6; maximum: 512)")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.exit(1, "No NVIDIA GPU is visible to PyTorch. Enable a GPU in your session and check its CUDA driver.\n")
    try:
        bars, history, future, columns = _inputs(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    source = "synthetic demo bars" if args.csv is None else str(args.csv)
    print(f"Kronos-small ({args.backend}) on {torch.cuda.get_device_name(0)} | {source}", file=sys.stderr)
    with redirect_stdout(sys.stderr):
        if args.backend == "native":
            from huggingface_hub import snapshot_download
            from kronos_ops.native_engine import NativeForecastEngine

            try:
                import _kronos_native  # noqa: F401
            except ImportError as exc:
                parser.exit(1, f"Native backend unavailable; install the matching kronos-next-native wheel: {exc}\n")
            model_dir, tokenizer_dir = (snapshot_download(repo_id=repo, revision=PINNED_HUB_REVISIONS[repo],
                                        allow_patterns=["config.json", "model.safetensors"]) for repo in (_MODEL, _TOKENIZER))
            engine = NativeForecastEngine(model_dir, tokenizer_dir, device="cuda", max_context=_CONTEXT)
            series = {"id": "cli", "values": bars.to_numpy().tolist(),
                      "timestamps": [v.isoformat() for v in history], "future_timestamps": [v.isoformat() for v in future],
                      "sample_count": 1, "seed": 0, "sampling": {"top_k": 1}}
            response = engine.forecast({"schema_version": 1, "request_id": "cli", "series": [series]})
            result = pd.DataFrame(response["series"][0]["mean"], index=future, columns=bars.columns, dtype=np.float32)
        else:
            model = Kronos.from_pretrained(_MODEL, revision=PINNED_HUB_REVISIONS[_MODEL], strict=True)
            tokenizer = KronosTokenizer.from_pretrained(_TOKENIZER, revision=PINNED_HUB_REVISIONS[_TOKENIZER], strict=True)
            predictor = KronosPredictor(model, tokenizer, device="cuda:0", max_context=_CONTEXT)
            result = predictor.predict(bars, history, future, len(future), top_k=1, seed=0, verbose=False)
    result.to_csv(sys.stdout, columns=columns, index_label="timestamps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
