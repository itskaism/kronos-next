#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONSOLE_SCRIPTS = (
    "kronos-forecast",
    "kronos-research",
    "kronos-dukascopy",
)


def _venv_executable(venv: Path, name: str) -> Path:
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return venv / scripts_dir / f"{name}{suffix}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _require_json_data_model(
    value: object, *, label: str, active: set[int] | None = None
) -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"{label} contains a non-scalar Unicode string") from exc
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite float")
        return
    if type(value) not in {list, dict}:
        raise ValueError(f"{label} contains a non-JSON value")

    seen = set() if active is None else active
    identity = id(value)
    if identity in seen:
        raise ValueError(f"{label} contains a cyclic container")
    seen.add(identity)
    try:
        if type(value) is list:
            for item in value:
                _require_json_data_model(item, label=label, active=seen)
        else:
            if any(type(key) is not str for key in value):
                raise ValueError(f"{label} contains a non-string object key")
            for key in value:
                _require_json_data_model(key, label=label, active=seen)
            for item in value.values():
                _require_json_data_model(item, label=label, active=seen)
    finally:
        seen.remove(identity)


def _serialize_json_strict(
    value: object, *, label: str, sort_keys: bool = False
) -> str:
    _require_json_data_model(value, label=label)
    text = json.dumps(value, sort_keys=sort_keys, allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must contain only Unicode scalar strings") from exc
    return text


def smoke_wheel(wheel: Path, *, runtime_lock: Path) -> dict[str, object]:
    wheel = wheel.resolve(strict=True)
    runtime_lock = runtime_lock.resolve(strict=True)
    if wheel.suffix != ".whl":
        raise ValueError(f"expected a wheel path, got: {wheel}")
    if not runtime_lock.is_file():
        raise ValueError(f"expected an exact runtime lock export, got: {runtime_lock}")

    with tempfile.TemporaryDirectory(prefix="kronos-wheel-smoke-") as temp_dir:
        root = Path(temp_dir)
        venv = root / "venv"
        outside_checkout = root / "outside-checkout"
        outside_checkout.mkdir()

        clean_env = os.environ.copy()
        for variable in (
            "PYTHONPATH",
            "UV_CONSTRAINT",
            "UV_EXCLUDE",
            "UV_OVERRIDE",
            "UV_PROJECT_ENVIRONMENT",
        ):
            clean_env.pop(variable, None)

        subprocess.run(
            ["uv", "venv", str(venv), "--python", sys.executable, "--no-config"],
            cwd=outside_checkout,
            env=clean_env,
            check=True,
        )
        python = _venv_executable(venv, "python")
        subprocess.run(
            [
                "uv",
                "pip",
                "sync",
                "--python",
                str(python),
                "--require-hashes",
                "--no-config",
                str(runtime_lock),
            ],
            cwd=outside_checkout,
            env=clean_env,
            check=True,
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                "--no-config",
                str(wheel),
            ],
            cwd=outside_checkout,
            env=clean_env,
            check=True,
        )
        subprocess.run(
            ["uv", "pip", "check", "--python", str(python), "--no-config"],
            cwd=outside_checkout,
            env=clean_env,
            check=True,
        )
        import_probe = subprocess.run(
            [
                str(python),
                "-c",
                (
                    "import json, kronos_next, kronos_ops, model, finetune_csv.preprocessing, finetune.utils.adapters; "
                    "assert kronos_next.Kronos is model.Kronos; "
                    "assert kronos_next.KronosPredictor is model.KronosPredictor; "
                    "assert kronos_next.KronosTokenizer is model.KronosTokenizer; "
                    "assert kronos_next.ForecastResult is model.ForecastResult; "
                    "print(json.dumps({"
                    "'kronos_next': kronos_next.__file__, "
                    "'kronos_ops': kronos_ops.__file__, 'model': model.__file__, "
                    "'finetune_csv': finetune_csv.preprocessing.__file__, "
                    "'finetune_utils': finetune.utils.adapters.__file__"
                    "}, sort_keys=True))"
                ),
            ],
            cwd=outside_checkout,
            env=clean_env,
            text=True,
            capture_output=True,
            check=True,
        )
        imported = json.loads(import_probe.stdout)
        for module_path in imported.values():
            if Path(module_path).resolve().is_relative_to(ROOT):
                raise RuntimeError(f"module leaked from the source checkout: {module_path}")

        for command in CONSOLE_SCRIPTS:
            subprocess.run(
                [str(_venv_executable(venv, command)), "--help"],
                cwd=outside_checkout,
                env=clean_env,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )

    return {
        "cli_count": len(CONSOLE_SCRIPTS),
        "dependency_check": "pass",
        "runtime_lock": runtime_lock.name,
        "runtime_lock_sha256": _sha256(runtime_lock),
        "imports": sorted(imported),
        "status": "pass",
        "wheel": wheel.name,
        "wheel_sha256": _sha256(wheel),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install a kronos-next wheel in a clean venv and smoke-test its runtime contract."
    )
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument(
        "--runtime-lock",
        type=Path,
        required=True,
        help="Hashed exact runtime requirements exported from uv.lock.",
    )
    args = parser.parse_args()
    print(
        _serialize_json_strict(
            smoke_wheel(args.wheel, runtime_lock=args.runtime_lock),
            label="wheel smoke result",
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
