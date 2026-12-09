"""Check visible CUDA devices with a real matmul; no model, DDP or timing claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _require_cuda(tensor, index: int) -> None:
    if tensor.device.type != "cuda" or tensor.device.index != index:
        raise RuntimeError(f"Expected a tensor on cuda:{index}; got {tensor.device}")


def _check_device(torch, index: int) -> dict:
    result = {"index": index, "name": None, "total_memory_bytes": None, "ok": False}
    try:
        properties = torch.cuda.get_device_properties(index)
        result.update(name=str(properties.name), total_memory_bytes=int(properties.total_memory))
        device = torch.device("cuda", index)
        left = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device=device)
        right = torch.tensor([[5., 6.], [7., 8.]], dtype=torch.float32, device=device)
        _require_cuda(left, index)
        _require_cuda(right, index)
        product = left @ right
        _require_cuda(product, index)
        torch.cuda.synchronize(device)
        actual = product.cpu().tolist()
        if actual != [[19., 22.], [43., 50.]]:
            raise RuntimeError("CUDA float32 matmul returned an unexpected result")
        result.update(ok=True, matmul_result=actual)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def collect_report(min_gpus: int = 1) -> dict:
    """Exercise every visible GPU and require at least ``min_gpus`` of them."""
    if type(min_gpus) is not int or min_gpus < 1:
        raise ValueError("min_gpus must be a positive integer")
    report = {
        "schema_version": 1,
        "ok": False,
        "python_version": platform.python_version(),
        "torch_version": None,
        "torch_cuda_version": None,
        "required_gpus": min_gpus,
        "visible_gpus": None,
        "cuda_available": None,
        "device_test": "float32_2x2_matmul",
        "devices": [],
        "errors": [],
    }
    try:
        import torch
    except Exception as exc:
        report["errors"].append(f"Cannot import torch: {type(exc).__name__}: {exc}")
        return report
    try:
        report["torch_version"] = str(torch.__version__)
        report["torch_cuda_version"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["visible_gpus"] = int(torch.cuda.device_count())
    except Exception as exc:
        report["errors"].append(f"CUDA discovery failed: {type(exc).__name__}: {exc}")
        return report
    if not report["cuda_available"]:
        report["errors"].append("CUDA is not available")
    if report["visible_gpus"] < min_gpus:
        report["errors"].append(f"Requires {min_gpus} GPUs; only {report['visible_gpus']} are visible")
    if report["cuda_available"]:
        for index in range(report["visible_gpus"]):
            result = _check_device(torch, index)
            report["devices"].append(result)
            if not result["ok"]:
                report["errors"].append(f"cuda:{index} failed its device check")
    report["ok"] = not report["errors"]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-gpus", type=_positive_int, default=1,
                        help="minimum visible GPU count; every visible GPU is tested (default: 1)")
    parser.add_argument("--output", type=Path,
                        help="also write JSON to this file; its parent directory must exist")
    args = parser.parse_args(argv)
    report = collect_report(args.min_gpus)
    if args.output is not None:
        try:
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                   encoding="utf-8")
        except OSError as exc:
            report["ok"] = False
            report["errors"].append(f"Cannot write report: {type(exc).__name__}: {exc}")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
