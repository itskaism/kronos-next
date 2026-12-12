"""Run a Kronos-small forecast on an NVIDIA GPU or CPU."""

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kronos_next import Kronos, KronosPredictor, KronosTokenizer
from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS, RELEASED_PAIR_MANIFESTS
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


def _validate_sampling(args):
    if args.samples < 1:
        raise ValueError("--samples must be >= 1")
    if args.top_k < 0:
        raise ValueError("--top-k must be >= 0")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError("--top-p must be finite and in (0, 1]")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        raise ValueError("--temperature must be finite and > 0")
    if not (0 <= args.seed < 2**63):
        raise ValueError("--seed must be in [0, 2**63)")


_PINNED_NATIVE_FILES = {
    "model": {
        "config.json": "5e0f6a605d5f81b5c9b559fe5cf716a1acb041c744e6f41bd05b097b7a685396",
        "model.safetensors": "b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020",
    },
    "tokenizer": {
        "config.json": "2366e7ccfec76cbc19cf3c4c1b9c5d901be336ca1e83f2d2292c9bff381b77a2",
        "model.safetensors": "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee",
    },
}


def _expected_native_files():
    manifest_path = Path(__file__).resolve().parents[1] / RELEASED_PAIR_MANIFESTS["Kronos-small"]
    if not manifest_path.is_file():
        return {role: dict(files) for role, files in _PINNED_NATIVE_FILES.items()}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = {a["role"]: a for a in manifest["artifacts"]}
    files = ("config.json", "model.safetensors")
    expected = {}
    for role, repo in (("model", _MODEL), ("tokenizer", _TOKENIZER)):
        artifact = artifacts["checkpoint" if role == "model" else role]
        revision = PINNED_HUB_REVISIONS[repo]
        if (artifact["repo_id"], artifact["revision"]) != (repo, revision):
            raise ValueError(f"release manifest does not match pinned {role} {repo}@{revision}")
        hashes = {entry["path"]: entry["sha256"] for entry in artifact["files"]}
        expected[role] = {name: hashes[name] for name in files}
    if expected != _PINNED_NATIVE_FILES:
        raise ValueError("pinned native file hashes disagree with evidence/checkpoint-manifest.json")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="history CSV with timestamps, open, high, low, close; default: synthetic demo")
    parser.add_argument("--backend", choices=("torch", "native"), default="torch",
                        help="forecast engine; native requires the matching optional Rust wheel")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="execution device (default: cuda)")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--freq", help="fixed interval between forecast bars, e.g. 1h (no market calendar)")
    schedule.add_argument("--future", type=Path, help="CSV of actual future session timestamps in a timestamps column")
    parser.add_argument("--steps", type=int, help="number of fixed-interval bars (default: 6; maximum: 512)")
    parser.add_argument("--samples", type=int, default=1, help="sample paths (default: 1)")
    parser.add_argument("--top-k", type=int, default=1, help="top-k filter, 0 disables (default: 1)")
    parser.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling probability in (0, 1] (default: 0.9)")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature > 0 (default: 1.0)")
    parser.add_argument("--seed", type=int, default=0, help="non-negative integer seed (default: 0)")
    parser.add_argument("--use-cache", action="store_true", default=False,
                        help="enable append-only KV cache until context slides (default: off)")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "No NVIDIA GPU is visible to PyTorch. Enable a GPU in your session and check its CUDA driver.\n")
    try:
        bars, history, future, columns = _inputs(args)
        _validate_sampling(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    source = "synthetic demo bars" if args.csv is None else str(args.csv)
    device_label = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    print(f"Kronos-small ({args.backend}) on {device_label} | {source}", file=sys.stderr)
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
            engine = NativeForecastEngine(
                model_dir,
                tokenizer_dir,
                device=args.device,
                max_context=_CONTEXT,
                evidence=True,
            )
            if engine.loaded_files != _expected_native_files():
                raise ValueError("decoded checkpoint bytes differ from evidence/checkpoint-manifest.json")
            series = {
                "id": "cli",
                "values": bars.to_numpy().tolist(),
                "timestamps": [v.isoformat() for v in history],
                "future_timestamps": [v.isoformat() for v in future],
                "sample_count": args.samples,
                "seed": args.seed,
                "sampling": {
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "top_p": args.top_p,
                    "generator": "torch_multinomial",
                },
            }
            response = engine.forecast({
                "schema_version": 1,
                "request_id": "cli",
                "use_cache": args.use_cache,
                "series": [series],
            })
            result = pd.DataFrame(response["series"][0]["mean"], index=future, columns=bars.columns, dtype=np.float32)
        else:
            model = Kronos.from_pretrained(_MODEL, revision=PINNED_HUB_REVISIONS[_MODEL], strict=True)
            tokenizer = KronosTokenizer.from_pretrained(_TOKENIZER, revision=PINNED_HUB_REVISIONS[_TOKENIZER], strict=True)
            predictor = KronosPredictor(
                model,
                tokenizer,
                device="cuda:0" if args.device == "cuda" else "cpu",
                max_context=_CONTEXT,
            )
            result = predictor.predict(
                bars,
                history,
                future,
                len(future),
                T=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                sample_count=args.samples,
                seed=args.seed,
                use_cache=args.use_cache,
                verbose=False,
            )
    result.to_csv(sys.stdout, columns=columns, index_label="timestamps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
