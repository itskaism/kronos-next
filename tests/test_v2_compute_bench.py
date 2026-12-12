from __future__ import annotations

import json
import math
from unittest import mock

import pytest
import torch

import scripts.bench_v2_compute as bench_v2_compute

_TINY_CONFIG = "batch=2,history=16,streams=2,channels=4,horizons=2,patch=4,width=16,heads=2,layers=1"


def test_v2_compute_bench_cpu_stdout_and_schema(capsys) -> None:
    rc = bench_v2_compute.main(
        [
            "--device",
            "cpu",
            "--configs",
            _TINY_CONFIG,
            "--warmup",
            "1",
            "--iters",
            "2",
            "--seed",
            "76",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert report["schema_version"] == 1
    assert report["warmup"] == 1
    assert report["iters"] == 2

    env = report["environment"]
    assert env["device"] == "cpu"
    assert env["seed"] == 76
    assert env["synthetic_benchmark_only"] is True
    assert env["market_skill_claim"] is False
    assert isinstance(env["torch"], str) and env["torch"]
    assert isinstance(env["numpy"], str) and env["numpy"]
    assert isinstance(env["python"], str) and env["python"]
    assert isinstance(env["device_name"], str) and env["device_name"]
    assert "cuda_version" in env

    results = report["results"]
    # 2 models x 2 modes = 4 records
    assert len(results) == 4
    pairs = {(r["model_name"], r["mode"]) for r in results}
    assert pairs == {
        ("ResidualVolatilityModel", "fp32"),
        ("ResidualVolatilityModel", "bf16_encoder_fp32_head"),
        ("MultiContextForecaster", "fp32"),
        ("MultiContextForecaster", "bf16_encoder_fp32_head"),
    }

    for rec in results:
        assert rec["p50_ms"] > 0.0
        assert rec["p95_ms"] > 0.0
        assert rec["mean_ms"] > 0.0
        assert rec["samples_per_sec"] > 0.0
        assert rec["parameter_count"] > 0
        assert rec["all_finite"] is True
        assert rec["loss_dtype"] == "torch.float32"
        assert rec["deterministic_replay_max_abs_diff"] == 0.0
        assert rec["peak_allocated_bytes"] is None
        assert rec["peak_reserved_bytes"] is None
        assert math.isfinite(rec["first_step_output_max_abs_diff"])
        assert math.isfinite(rec["first_step_loss_abs_diff"])
        assert math.isfinite(rec["second_step_output_max_abs_diff"])
        assert math.isfinite(rec["second_step_loss_abs_diff"])
        assert rec["first_step_output_max_abs_diff"] >= 0.0
        assert rec["first_step_loss_abs_diff"] >= 0.0
        assert rec["second_step_output_max_abs_diff"] >= 0.0
        assert rec["second_step_loss_abs_diff"] >= 0.0

        if rec["mode"] == "fp32":
            assert rec["first_step_output_max_abs_diff"] == 0.0
            assert rec["first_step_loss_abs_diff"] == 0.0
            assert rec["second_step_output_max_abs_diff"] == 0.0
            assert rec["second_step_loss_abs_diff"] == 0.0

        if rec["model_name"] == "ResidualVolatilityModel":
            assert rec["output_dtypes"] == {"variance": "torch.float32"}
        else:
            assert rec["output_dtypes"] == {
                "event_probability": "torch.float32",
                "return_quantiles": "torch.float32",
                "variance": "torch.float32",
            }


def test_v2_compute_bench_writes_out_file(tmp_path, capsys) -> None:
    out_path = tmp_path / "bench_report.json"
    rc = bench_v2_compute.main(
        [
            "--device",
            "cpu",
            "--configs",
            json.dumps(
                [
                    {
                        "batch": 2,
                        "history": 16,
                        "streams": 1,
                        "channels": 4,
                        "horizons": 2,
                        "patch": 4,
                        "width": 16,
                        "heads": 2,
                        "layers": 1,
                    }
                ]
            ),
            "--warmup",
            "0",
            "--iters",
            "1",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert out_path.is_file()
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(report["results"]) == 4


def test_v2_compute_bench_rejects_invalid_device() -> None:
    with pytest.raises(SystemExit) as excinfo:
        bench_v2_compute.main(["--device", "tpu", "--iters", "1"])
    assert excinfo.value.code != 0


def test_v2_compute_bench_rejects_zero_iters() -> None:
    with pytest.raises(SystemExit) as excinfo:
        bench_v2_compute.main(["--device", "cpu", "--iters", "0"])
    assert excinfo.value.code != 0


def test_v2_compute_bench_refuses_cuda_when_unavailable(capsys) -> None:
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        rc = bench_v2_compute.main(
            [
                "--device",
                "cuda",
                "--configs",
                _TINY_CONFIG,
                "--warmup",
                "0",
                "--iters",
                "1",
            ]
        )
    assert rc != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "CUDA" in captured.err
