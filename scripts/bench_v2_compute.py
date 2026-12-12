#!/usr/bin/env python3
"""Profile V2 experimental models under FP32 vs BF16-encoder/FP32-head autocast.

Synthetic benchmark only: measures training-step latency, throughput, memory,
precision invariants, and deterministic replay on synthetic tensors. Makes no
market-skill or model-promotion claim.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import platform
import sys
import time

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch.nn import functional as F

from kronos_ops.context_fusion import MultiContextForecaster, pinball_loss
from kronos_ops.residual_volatility import ResidualVolatilityModel, qlike_loss

MODES = ("fp32", "bf16_encoder_fp32_head")

DEFAULT_CONFIGS: tuple[dict[str, int], ...] = (
    {"batch": 16, "history": 64, "streams": 1, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
    {"batch": 16, "history": 64, "streams": 4, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
    {"batch": 16, "history": 256, "streams": 1, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
    {"batch": 16, "history": 256, "streams": 4, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
    {"batch": 16, "history": 512, "streams": 1, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
    {"batch": 16, "history": 512, "streams": 4, "channels": 8, "horizons": 4, "patch": 8, "width": 64, "heads": 4, "layers": 2},
)

_CONFIG_DEFAULTS: dict[str, int] = {
    "batch": 16,
    "history": 64,
    "streams": 1,
    "channels": 8,
    "horizons": 4,
    "patch": 8,
    "width": 64,
    "heads": 4,
    "layers": 2,
}


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _validate_config(raw: dict) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise ValueError("each config entry must be a mapping")
    unknown = set(raw) - set(_CONFIG_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    merged = dict(_CONFIG_DEFAULTS)
    for key, value in raw.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"config {key!r} must be a positive integer")
        merged[key] = value
    if merged["history"] % merged["patch"] != 0:
        raise ValueError("history must be divisible by patch")
    if merged["width"] % merged["heads"] != 0:
        raise ValueError("width must be divisible by heads")
    return merged


def parse_configs(spec: str | None) -> list[dict[str, int]]:
    """Parse --configs from JSON string, JSON file path, or semicolon-separated key=value specs."""
    if spec is None:
        return [dict(cfg) for cfg in DEFAULT_CONFIGS]
    text = spec.strip()
    if not text:
        raise ValueError("--configs must not be empty")
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        entries = [parsed] if isinstance(parsed, dict) else parsed
        if not isinstance(entries, list) or not entries:
            raise ValueError("--configs JSON must be a non-empty object or list of objects")
        return [_validate_config(item) for item in entries]
    candidate_path = Path(text)
    if candidate_path.is_file():
        parsed = json.loads(candidate_path.read_text(encoding="utf-8"))
        entries = [parsed] if isinstance(parsed, dict) else parsed
        if not isinstance(entries, list) or not entries:
            raise ValueError("configs file must contain a non-empty JSON object or list")
        return [_validate_config(item) for item in entries]
    configs: list[dict[str, int]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        item: dict[str, int] = {}
        for pair in chunk.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(f"invalid config token {pair!r}; expected key=value")
            key, val = pair.split("=", 1)
            key = key.strip()
            try:
                item[key] = int(val.strip())
            except ValueError as exc:
                raise ValueError(f"config {key!r} must be an integer") from exc
        configs.append(_validate_config(item))
    if not configs:
        raise ValueError("--configs produced no valid configurations")
    return configs


def _resolve_device(device_str: str) -> torch.device:
    if device_str not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device {device_str!r}; expected 'cpu' or 'cuda'")
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested via --device cuda, but torch.cuda.is_available() is False")
        return torch.device("cuda", 0)
    return torch.device("cpu")


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return cpu


def _autocast_context(device: torch.device, mode: str):
    if mode == "fp32":
        return nullcontext()
    if mode == "bf16_encoder_fp32_head":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    raise ValueError(f"unsupported mode {mode!r}")


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _seed_all(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _build_residual_volatility(cfg: dict[str, int], seed: int, device: torch.device):
    _seed_all(seed, device)
    model = ResidualVolatilityModel(
        channels=cfg["channels"],
        history=cfg["history"],
        horizons=cfg["horizons"],
        patch=cfg["patch"],
        width=cfg["width"],
        heads=cfg["heads"],
        layers=cfg["layers"],
    ).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1009)
    b, h, c, k = cfg["batch"], cfg["history"], cfg["channels"], cfg["horizons"]
    features = torch.randn((b, h, c), generator=gen, dtype=torch.float32).to(device)
    observed = (torch.rand((b, h, c), generator=gen) > 0.1).to(device)
    observed[:, 0, 0] = True
    baseline = (torch.rand((b, k), generator=gen, dtype=torch.float32) * 0.5 + 0.25).to(device)
    actual_var = (torch.rand((b, k), generator=gen, dtype=torch.float32) * 0.5 + 0.25).to(device)
    batch = {
        "features": features,
        "observed": observed,
        "baseline": baseline,
        "actual_variance": actual_var,
    }
    return model, batch


def _build_multi_context(cfg: dict[str, int], seed: int, device: torch.device):
    _seed_all(seed, device)
    model = MultiContextForecaster(
        streams=cfg["streams"],
        history=cfg["history"],
        channels=cfg["channels"],
        horizons=cfg["horizons"],
        patch=cfg["patch"],
        width=cfg["width"],
        heads=cfg["heads"],
        layers=cfg["layers"],
        domains=2,
    ).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed + 2027)
    b, s, h, c, k = cfg["batch"], cfg["streams"], cfg["history"], cfg["channels"], cfg["horizons"]
    values = torch.randn((b, s, h, c), generator=gen, dtype=torch.float32).to(device)
    observed = (torch.rand((b, s, h, c), generator=gen) > 0.1).to(device)
    observed[:, 0, 0, 0] = True
    domain_ids = torch.randint(0, 2, (b,), generator=gen, dtype=torch.long).to(device)
    baseline = (torch.rand((b, k), generator=gen, dtype=torch.float32) * 0.5 + 0.25).to(device)
    actual_returns = torch.randn((b, k), generator=gen, dtype=torch.float32).to(device) * 0.05
    actual_var = (torch.rand((b, k), generator=gen, dtype=torch.float32) * 0.5 + 0.25).to(device)
    actual_event = (torch.rand((b, k), generator=gen, dtype=torch.float32) > 0.5).to(torch.float32).to(device)
    batch = {
        "values": values,
        "observed": observed,
        "domain_ids": domain_ids,
        "baseline": baseline,
        "actual_returns": actual_returns,
        "actual_variance": actual_var,
        "actual_event": actual_event,
    }
    return model, batch


def _train_step(
    model_name: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    mode: str,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, bool]:
    optimizer.zero_grad(set_to_none=True)
    with _autocast_context(device, mode):
        if model_name == "ResidualVolatilityModel":
            variance = model(batch["features"], batch["observed"], batch["baseline"])
            outputs = {"variance": variance}
        elif model_name == "MultiContextForecaster":
            outputs = model(batch["values"], batch["observed"], batch["domain_ids"], batch["baseline"])
        else:
            raise ValueError(f"unknown model_name {model_name!r}")

    for out_name, tensor in outputs.items():
        if tensor.dtype != torch.float32:
            raise RuntimeError(
                f"{model_name} output {out_name!r} returned {tensor.dtype} under mode={mode!r}; "
                "expected torch.float32"
            )

    if model_name == "ResidualVolatilityModel":
        loss = qlike_loss(batch["actual_variance"], outputs["variance"])
    else:
        loss_pinball = pinball_loss(batch["actual_returns"], outputs["return_quantiles"], model.quantiles)
        loss_qlike = qlike_loss(batch["actual_variance"], outputs["variance"])
        loss_bce = F.binary_cross_entropy(outputs["event_probability"], batch["actual_event"])
        loss = loss_pinball + loss_qlike + loss_bce

    if loss.dtype != torch.float32:
        raise RuntimeError(
            f"{model_name} loss returned {loss.dtype} under mode={mode!r}; expected torch.float32"
        )

    loss.backward()

    grads_finite = True
    for param in model.parameters():
        if param.requires_grad:
            if param.grad is None or not bool(torch.isfinite(param.grad).all()):
                grads_finite = False
                break

    outputs_finite = all(bool(torch.isfinite(t).all()) for t in outputs.values())
    loss_finite = bool(torch.isfinite(loss))
    step_finite = outputs_finite and loss_finite and grads_finite

    optimizer.step()
    detached_outputs = {k: v.detach().clone() for k, v in outputs.items()}
    return detached_outputs, loss.detach().clone(), step_finite


def _max_output_abs_diff(lhs: dict[str, torch.Tensor], rhs: dict[str, torch.Tensor]) -> float:
    max_diff = 0.0
    for key in lhs:
        diff = float((lhs[key] - rhs[key]).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _profile_model_config(
    model_name: str,
    cfg: dict[str, int],
    *,
    device: torch.device,
    warmup: int,
    iters: int,
    seed: int,
) -> list[dict]:
    if model_name == "ResidualVolatilityModel":
        base_model, batch = _build_residual_volatility(cfg, seed, device)
        recorded_cfg = {k: v for k, v in cfg.items() if k != "streams"}
    elif model_name == "MultiContextForecaster":
        base_model, batch = _build_multi_context(cfg, seed, device)
        recorded_cfg = dict(cfg)
    else:
        raise ValueError(f"unknown model_name {model_name!r}")

    initial_state = copy.deepcopy(base_model.state_dict())
    param_count = int(sum(p.numel() for p in base_model.parameters()))
    fp32_first_outputs: dict[str, torch.Tensor] | None = None
    fp32_first_loss: torch.Tensor | None = None
    fp32_second_outputs: dict[str, torch.Tensor] | None = None
    fp32_second_loss: torch.Tensor | None = None
    records: list[dict] = []

    for mode in MODES:
        # First- and second-step runs from identical initial weights & batch.
        # Measuring step 2 ensures zero-initialized residual heads are nonzero.
        model_first = copy.deepcopy(base_model).to(device)
        model_first.load_state_dict(copy.deepcopy(initial_state))
        opt_first = torch.optim.AdamW(model_first.parameters(), lr=1e-3)
        first_outputs, first_loss, first_finite = _train_step(
            model_name, model_first, opt_first, batch, device, mode
        )
        second_outputs, second_loss, second_finite = _train_step(
            model_name, model_first, opt_first, batch, device, mode
        )

        # Deterministic replay from identical initial weights & batch
        model_replay = copy.deepcopy(base_model).to(device)
        model_replay.load_state_dict(copy.deepcopy(initial_state))
        opt_replay = torch.optim.AdamW(model_replay.parameters(), lr=1e-3)
        replay_outputs, replay_loss, replay_finite = _train_step(
            model_name, model_replay, opt_replay, batch, device, mode
        )
        replay_out_diff = _max_output_abs_diff(first_outputs, replay_outputs)
        replay_loss_diff = float((first_loss - replay_loss).abs().item())
        deterministic_replay_max_abs_diff = max(replay_out_diff, replay_loss_diff)

        if mode == "fp32":
            fp32_first_outputs = first_outputs
            fp32_first_loss = first_loss
            fp32_second_outputs = second_outputs
            fp32_second_loss = second_loss
            first_step_output_max_abs_diff = 0.0
            first_step_loss_abs_diff = 0.0
            second_step_output_max_abs_diff = 0.0
            second_step_loss_abs_diff = 0.0
        else:
            assert (
                fp32_first_outputs is not None
                and fp32_first_loss is not None
                and fp32_second_outputs is not None
                and fp32_second_loss is not None
            )
            first_step_output_max_abs_diff = _max_output_abs_diff(first_outputs, fp32_first_outputs)
            first_step_loss_abs_diff = float((first_loss - fp32_first_loss).abs().item())
            second_step_output_max_abs_diff = _max_output_abs_diff(second_outputs, fp32_second_outputs)
            second_step_loss_abs_diff = float((second_loss - fp32_second_loss).abs().item())

        # Timed benchmark loop
        model_timed = copy.deepcopy(base_model).to(device)
        model_timed.load_state_dict(copy.deepcopy(initial_state))
        opt_timed = torch.optim.AdamW(model_timed.parameters(), lr=1e-3)

        all_finite = first_finite and second_finite and replay_finite
        for _ in range(warmup):
            _, _, step_ok = _train_step(model_name, model_timed, opt_timed, batch, device, mode)
            all_finite = all_finite and step_ok

        _sync_if_cuda(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        times_ms: list[float] = []
        last_outputs = first_outputs
        last_loss = first_loss
        for _ in range(iters):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            last_outputs, last_loss, step_ok = _train_step(
                model_name, model_timed, opt_timed, batch, device, mode
            )
            _sync_if_cuda(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(elapsed_ms)
            all_finite = all_finite and step_ok

        peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None

        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        samples_per_sec = float(cfg["batch"] / (mean_ms / 1000.0)) if mean_ms > 0.0 else 0.0

        record = {
            "model_name": model_name,
            "config": recorded_cfg,
            "mode": mode,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "mean_ms": mean_ms,
            "samples_per_sec": samples_per_sec,
            "parameter_count": param_count,
            "output_dtypes": {k: str(v.dtype) for k, v in sorted(last_outputs.items())},
            "loss_dtype": str(last_loss.dtype),
            "all_finite": bool(all_finite),
            "deterministic_replay_max_abs_diff": float(deterministic_replay_max_abs_diff),
            "first_step_output_max_abs_diff": float(first_step_output_max_abs_diff),
            "first_step_loss_abs_diff": float(first_step_loss_abs_diff),
            "second_step_output_max_abs_diff": float(second_step_output_max_abs_diff),
            "second_step_loss_abs_diff": float(second_step_loss_abs_diff),
            "peak_allocated_bytes": peak_allocated_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
        }
        for numeric_key in (
            "p50_ms",
            "p95_ms",
            "mean_ms",
            "samples_per_sec",
            "deterministic_replay_max_abs_diff",
            "first_step_output_max_abs_diff",
            "first_step_loss_abs_diff",
            "second_step_output_max_abs_diff",
            "second_step_loss_abs_diff",
        ):
            if not math.isfinite(record[numeric_key]):
                raise RuntimeError(f"non-finite benchmark metric {numeric_key!r} for {model_name}/{mode}")
        records.append(record)

    return records


def run_benchmark(
    *,
    device_str: str = "cpu",
    configs: list[dict[str, int]] | None = None,
    warmup: int = 3,
    iters: int = 20,
    seed: int = 76,
) -> dict:
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    device = _resolve_device(device_str)
    resolved_configs = [dict(c) for c in (DEFAULT_CONFIGS if configs is None else configs)]
    if not resolved_configs:
        raise ValueError("configs must be non-empty")
    validated_configs = [_validate_config(c) for c in resolved_configs]

    results: list[dict] = []

    # ResidualVolatilityModel is single-stream; deduplicate configs on its shape parameters.
    seen_rv_keys: set[tuple[int, ...]] = set()
    for cfg in validated_configs:
        rv_key = (
            cfg["batch"],
            cfg["history"],
            cfg["channels"],
            cfg["horizons"],
            cfg["patch"],
            cfg["width"],
            cfg["heads"],
            cfg["layers"],
        )
        if rv_key in seen_rv_keys:
            continue
        seen_rv_keys.add(rv_key)
        results.extend(
            _profile_model_config(
                "ResidualVolatilityModel",
                cfg,
                device=device,
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
        )

    for cfg in validated_configs:
        results.extend(
            _profile_model_config(
                "MultiContextForecaster",
                cfg,
                device=device,
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
        )

    report = {
        "schema_version": 1,
        "environment": {
            "torch": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "device": device.type,
            "device_name": _device_name(device),
            "numpy": str(np.__version__),
            "python": platform.python_version(),
            "seed": seed,
            "synthetic_benchmark_only": True,
            "market_skill_claim": False,
        },
        "warmup": warmup,
        "iters": iters,
        "results": results,
    }
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution device; 'cuda' fails closed when unavailable (default: cpu).",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help=(
            "Optional JSON string, JSON file path, or semicolon-separated key=value specs "
            "(e.g. 'batch=4,history=16,streams=1,channels=4,horizons=2,patch=4,width=16,heads=2,layers=1')."
        ),
    )
    parser.add_argument("--warmup", type=_non_negative_int, default=3, help="Warmup steps per run (default: 3).")
    parser.add_argument("--iters", type=_positive_int, default=20, help="Timed iterations per run (default: 20).")
    parser.add_argument("--seed", type=int, default=76, help="Deterministic RNG seed (default: 76).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path; prints canonical JSON to stdout if omitted.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        configs = parse_configs(args.configs)
        report = run_benchmark(
            device_str=args.device,
            configs=configs,
            warmup=args.warmup,
            iters=args.iters,
            seed=args.seed,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
