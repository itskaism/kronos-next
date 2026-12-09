"""Offline CUDA-preflight controls, runnable without torch or pytest installed."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import gpu_preflight


class FakeTensor:
    def __init__(self, backend, values, device):
        self.backend, self.values, self.device = backend, values, device

    def __matmul__(self, other):
        index = self.device.index
        self.backend.step("matmul", index)
        values = [[sum(a * b for a, b in zip(row, column))
                   for column in zip(*other.values)] for row in self.values]
        if index in self.backend.bad_results:
            values[0][0] = float("nan")
        device = self.backend.placements.get(("output", index), self.device)
        return FakeTensor(self.backend, values, device)

    def cpu(self):
        self.backend.step("copy_to_cpu", self.device.index)
        return SimpleNamespace(tolist=lambda: self.values)


class FakeTorch:
    __version__ = "test-torch"
    version = SimpleNamespace(cuda="test-cuda")
    float32 = object()

    def __init__(self, count=2, available=True):
        self.calls, self.failures, self.placements, self.bad_results = [], set(), {}, set()
        self.cuda = SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: count,
            get_device_properties=self.properties,
            synchronize=lambda device: self.step("synchronize", device.index),
        )

    @staticmethod
    def device(kind, index):
        return SimpleNamespace(type=kind, index=index)

    def step(self, phase, index):
        self.calls.append((phase, index))
        if (phase, index) in self.failures:
            raise RuntimeError("Simulated device failure")

    def properties(self, index):
        self.step("properties", index)
        return SimpleNamespace(name=f"Mock GPU {index}", total_memory=8 * 1024**3)

    def tensor(self, values, *, dtype, device):
        if dtype is not self.float32:
            raise AssertionError("The preflight must explicitly use FP32")
        self.step("allocate", device.index)
        return FakeTensor(self, values, self.placements.get(("input", device.index), device))


class GpuPreflightTests(unittest.TestCase):
    def report(self, backend, minimum=1):
        with patch.dict(sys.modules, {"torch": backend}):
            return gpu_preflight.collect_report(minimum)

    def cli(self, backend, args):
        output = io.StringIO()
        with patch.dict(sys.modules, {"torch": backend}), contextlib.redirect_stdout(output):
            code = gpu_preflight.main(args)
        return code, json.loads(output.getvalue())

    def test_every_visible_device_runs_and_synchronizes_its_own_matmul(self):
        backend = FakeTorch(count=2)
        report = self.report(backend, minimum=1)
        self.assertTrue(report["ok"])
        self.assertEqual((report["required_gpus"], report["visible_gpus"]), (1, 2))
        self.assertEqual(report["torch_version"], backend.__version__)
        self.assertEqual(report["torch_cuda_version"], backend.version.cuda)
        self.assertEqual(len(report["devices"]), 2)
        for index, result in enumerate(report["devices"]):
            self.assertTrue(result["ok"])
            self.assertEqual(result["name"], f"Mock GPU {index}")
            self.assertEqual(result["total_memory_bytes"], 8 * 1024**3)
            self.assertEqual(result["matmul_result"], [[19., 22.], [43., 50.]])
            self.assertEqual(backend.calls.count(("allocate", index)), 2)
            self.assertEqual(backend.calls.count(("matmul", index)), 1)
            self.assertEqual(backend.calls.count(("synchronize", index)), 1)
            self.assertLess(backend.calls.index(("matmul", index)),
                            backend.calls.index(("synchronize", index)))

    def test_minimum_count_fails_even_when_the_visible_devices_work(self):
        report = self.report(FakeTorch(count=2), minimum=3)
        self.assertFalse(report["ok"])
        self.assertEqual(report["visible_gpus"], 2)
        self.assertEqual(len(report["devices"]), 2)
        self.assertTrue(all(device["ok"] for device in report["devices"]))

    def test_unavailable_cuda_does_not_run_a_cpu_substitute(self):
        backend = FakeTorch(count=0, available=False)
        code, report = self.cli(backend, [])
        self.assertEqual(code, 1)
        self.assertFalse(report["cuda_available"])
        self.assertFalse(report["ok"])
        self.assertEqual(backend.calls, [])

    def test_cpu_or_wrong_gpu_placement_is_refused(self):
        for phase in ("input", "output"):
            for wrong_device in (FakeTorch.device("cpu", None), FakeTorch.device("cuda", 0)):
                with self.subTest(
                    phase=phase, device_type=wrong_device.type, device_index=wrong_device.index
                ):
                    backend = FakeTorch(count=2)
                    backend.placements[(phase, 1)] = wrong_device
                    report = self.report(backend)
                    self.assertFalse(report["ok"])
                    self.assertTrue(report["devices"][0]["ok"])
                    self.assertFalse(report["devices"][1]["ok"])
                    if phase == "input":
                        self.assertNotIn(("matmul", 1), backend.calls)

    def test_device_failures_are_reported_and_other_devices_are_still_checked(self):
        for phase in ("properties", "allocate", "matmul", "synchronize", "copy_to_cpu"):
            with self.subTest(phase=phase):
                backend = FakeTorch(count=2)
                backend.failures.add((phase, 0))
                code, report = self.cli(backend, ["--min-gpus", "2"])
                self.assertEqual(code, 1)
                self.assertFalse(report["devices"][0]["ok"])
                self.assertIn("error", report["devices"][0])
                self.assertTrue(report["devices"][1]["ok"])

    def test_wrong_nonfinite_result_fails_with_valid_json(self):
        backend = FakeTorch(count=1)
        backend.bad_results.add(0)
        code, report = self.cli(backend, [])
        self.assertEqual(code, 1)
        self.assertFalse(report["devices"][0]["ok"])
        self.assertNotIn("matmul_result", report["devices"][0])
        json.dumps(report, allow_nan=False)

    def test_missing_torch_is_a_structured_failure(self):
        report = self.report(None)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["torch_version"])
        self.assertIsNone(report["visible_gpus"])
        self.assertTrue(report["errors"])

    def test_cuda_discovery_exception_fails_before_device_execution(self):
        backend = FakeTorch()
        with patch.object(backend.cuda, "device_count", side_effect=RuntimeError("Discovery failed")):
            code, report = self.cli(backend, [])
        self.assertEqual(code, 1)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["visible_gpus"])
        self.assertEqual(report["devices"], [])
        self.assertEqual(backend.calls, [])
        self.assertTrue(report["errors"])

    def test_cli_writes_the_same_report_it_prints(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gpu-preflight.json"
            code, report = self.cli(FakeTorch(), ["--min-gpus", "2", "--output", str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(report["ok"])
            self.assertEqual(json.loads(path.read_text()), report)

    def test_output_write_failure_is_nonzero_and_stdout_remains_json(self):
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.cli(FakeTorch(count=1), ["--output", directory])
            self.assertEqual(code, 1)
            self.assertFalse(report["ok"])
            self.assertTrue(report["devices"][0]["ok"])
            self.assertTrue(report["errors"])

    def test_invalid_minimum_is_rejected_before_import_or_device_calls(self):
        for value in ("0", "-1", "not-a-number"):
            with self.subTest(value=value), patch.object(gpu_preflight, "collect_report") as collect:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    gpu_preflight.main(["--min-gpus", value])
                self.assertEqual(error.exception.code, 2)
                collect.assert_not_called()

    def test_standalone_cli_reports_missing_torch_without_site_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report.json"
            process = subprocess.run(
                [sys.executable, "-I", "-S", str(Path(gpu_preflight.__file__).resolve()),
                 "--output", str(output)], capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 1, process.stderr)
            report = json.loads(process.stdout)
            self.assertFalse(report["ok"])
            self.assertIsNone(report["torch_version"])
            self.assertTrue(report["errors"])
            self.assertEqual(json.loads(output.read_text()), report)


if __name__ == "__main__":
    unittest.main()
