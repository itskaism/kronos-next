from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
RUST_WORKFLOW = ROOT / ".github" / "workflows" / "rust.yml"
RUST_JOBS = {"rust-checks", "rust-parity"}
REQUIRED_JOBS = {
    "offline-tests",
    "checkpoint-regression",
    "package-smoke",
    "quality-security",
    "dependency-audit",
    "lowest-dependencies",
}
PINNED_ACTION = re.compile(r"^[^@]+@[0-9a-f]{40}$")
APPROVED_ACTIONS = {
    "actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09",
    "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1",
    "actions/setup-node@249970729cb0ef3589644e2896645e5dc5ba9c38",
    "actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02",
    "astral-sh/setup-uv@37802adc94f370d6bfd71619e3f0bf239e1f3b78",
    "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9",
}


def _workflow(path: Path = WORKFLOW) -> dict:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _commands(job: dict) -> str:
    return "\n".join(
        step["run"] for step in job["steps"] if isinstance(step.get("run"), str)
    )


def test_ci_has_all_mandatory_p0_jobs():
    jobs = _workflow()["jobs"]
    assert REQUIRED_JOBS <= set(jobs)


def test_all_actions_are_pinned_and_checkout_drops_credentials():
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    assert {WORKFLOW, RUST_WORKFLOW} <= set(workflows)
    jobs = [job for path in workflows for job in _workflow(path)["jobs"].values()]
    for job in jobs:
        for step in job["steps"]:
            action = step.get("uses")
            if action is None:
                continue
            assert PINNED_ACTION.fullmatch(action), action
            assert action in APPROVED_ACTIONS, action
            if action.startswith("actions/checkout@"):
                assert step.get("with", {}).get("persist-credentials") is False


def test_offline_ci_is_full_cross_version_and_socket_blocked():
    job = _workflow()["jobs"]["offline-tests"]
    commands = _commands(job)
    assert (
        'pytest -m "not checkpoint and not package" --disable-socket' in commands
    )
    assert "focused" not in commands.lower()


def test_locked_and_lowest_jobs_cover_the_supported_python_range():
    jobs = _workflow()["jobs"]
    versions = {"3.11", "3.12", "3.13"}
    for name in ("offline-tests", "package-smoke", "dependency-audit", "lowest-dependencies"):
        assert set(jobs[name]["strategy"]["matrix"]["python-version"]) == versions
    minimums = " ".join(_commands(jobs["lowest-dependencies"]).split())
    assert "uv pip compile pyproject.toml --all-extras" in minimums
    assert "--resolution lowest-direct --generate-hashes" in minimums
    assert "--require-hashes" in minimums
    assert "pip-audit" in minimums and "--strict" in minimums
    assert 'pytest -m "not checkpoint and not package" --disable-socket' in minimums
    assert "scripts/run_network_isolated.py" in minimums


def test_checkpoint_matrix_preserves_the_required_check_context():
    job = _workflow()["jobs"]["checkpoint-regression"]
    assert job["name"] == "${{ matrix.check-name }}"
    matrix = job["strategy"]["matrix"]
    assert set(matrix) == {"include"}
    assert len(matrix["include"]) == 2
    # The main ruleset requires this exact existing context. Adding a Python
    # version must not replace it, and the additional checkpoint gate must stay.
    assert {(row["python-version"], row["check-name"]) for row in matrix["include"]} == {
        ("3.11", "checkpoint regression / pinned revisions"),
        ("3.13", "checkpoint regression / Python 3.13"),
    }


def test_offline_suite_runs_on_xdist_workers_and_gates_stay_serial() -> None:
    jobs = _workflow()["jobs"]
    offline = " ".join(_commands(jobs["offline-tests"]).split())
    assert (
        'python -m pytest -m "not checkpoint and not package" --disable-socket'
        " -n auto --dist worksteal" in offline
    )
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^\s*"pytest-xdist==[0-9.]+",$', pyproject, re.MULTILINE)
    for job_name in ("checkpoint-regression", "package-smoke"):
        commands = " ".join(_commands(jobs[job_name]).split())
        assert " -n " not in commands, job_name
        assert "--numprocesses" not in commands, job_name


def test_checkpoint_is_an_explicit_mandatory_job():
    jobs = _workflow()["jobs"]
    checkpoint_commands = _commands(jobs["checkpoint-regression"])
    assert "pytest -m checkpoint --disable-socket" in checkpoint_commands
    assert "tests/test_kronos_regression.py" not in checkpoint_commands


def test_package_job_builds_stages_installs_and_smokes_the_wheel():
    commands = _commands(_workflow()["jobs"]["package-smoke"])
    assert "python -m pytest -m package" in commands
    assert "tests/test_package_contract.py" not in commands
    assert "scripts/build_wheel.py" in commands
    assert "scripts/smoke_wheel.py" in commands
    assert "dist/*.whl" in commands


def test_quality_job_checks_lock_workflow_and_source_security():
    workflow = _workflow()
    assert "UV_FROZEN" not in workflow.get("env", {})
    job = workflow["jobs"]["quality-security"]
    checkout = next(
        step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["fetch-depth"] == 0
    commands = _commands(job)
    assert "uv lock --check" in commands
    assert "actionlint" in commands
    assert "bandit" in commands
    assert "bandit -q -r kronos_ops model scripts -lll" in commands
    assert "zizmor@1.29.0" in commands


def test_dependency_audit_covers_each_python_and_exact_exceptions():
    job = _workflow()["jobs"]["dependency-audit"]
    commands = _commands(job)
    exceptions = (ROOT / "docs" / "security-exceptions.md").read_text(
        encoding="utf-8"
    )
    for token in (
        "uv export --locked",
        "--no-dev",
        "--no-emit-project",
        "--python",
        "pip-audit",
        "--no-deps",
        "--disable-pip",
    ):
        assert token in commands
    # Both advisories were retired on 2026-08-05 once the checkpoint parity gate
    # passed under torch 2.13.0. The audit must now run with NO --ignore-vuln
    # flags: asserting their absence is what stops one silently reappearing.
    assert "--ignore-vuln" not in commands
    workflow_text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(
        encoding="utf-8"
    )
    for advisory in ("GHSA-rrmf-rvhw-rf47", "PYSEC-2026-3447"):
        assert f"--ignore-vuln {advisory}" not in workflow_text
        # The documentation still records them, as retired entries with the
        # evidence that closed them -- deleting that history would lose the
        # audit trail.
        assert advisory in exceptions


def test_checkpoint_job_verifies_receipt_before_offline_parity() -> None:
    job = _workflow()["jobs"]["checkpoint-regression"]
    steps = job["steps"]
    names = [step.get("name", "") for step in steps]
    verify_index = names.index("Verify checkpoint and tokenizer evidence")
    parity_index = names.index("Run checkpoint parity from the verified snapshot")
    assert verify_index < parity_index

    verify = steps[verify_index]
    parity = steps[parity_index]
    assert "scripts/verify_checkpoint_manifest.py" in verify["run"]
    assert "evidence/checkpoint-manifest.json" in verify["run"]
    assert "checkpoint-verification.json" in verify["run"]
    assert "--snapshot-dir" in verify["run"]
    assert parity["env"] == {
        "HF_HUB_OFFLINE": "1",
        "KRONOS_CHECKPOINT_RECEIPT": "${{ runner.temp }}/checkpoint-verification.json",
        "KRONOS_CHECKPOINT_SNAPSHOT": "${{ runner.temp }}/checkpoint-snapshot",
        "UV_OFFLINE": "1",
    }
    assert "pytest -m checkpoint" in parity["run"]
    assert "--disable-socket" in parity["run"]

    upload = next(
        step for step in steps if step.get("name") == "Upload checkpoint verification receipt"
    )
    assert upload["with"]["path"].endswith("checkpoint-verification.json")
    assert upload["with"]["if-no-files-found"] == "error"
    assert "*.safetensors" not in upload["with"]["path"]


def test_package_smoke_is_bound_to_the_exact_runtime_lock() -> None:
    job = _workflow()["jobs"]["package-smoke"]
    commands = _commands(job)
    for token in (
        "uv export --locked",
        "--no-dev",
        "--no-emit-project",
        '--python "${{ matrix.python-version }}"',
        '"$RUNNER_TEMP/runtime-lock.txt"',
        'scripts/smoke_wheel.py --wheel dist/*.whl --runtime-lock "$RUNNER_TEMP/runtime-lock.txt"',
    ):
        assert token in commands
    package_export = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Export the exact runtime lock for wheel smoke"
    )
    assert "--no-hashes" not in package_export

    smoke_source = (ROOT / "scripts" / "smoke_wheel.py").read_text(encoding="utf-8")
    assert '"--runtime-lock"' in smoke_source
    assert "from kronos_ops" not in smoke_source
    assert "import kronos_ops" not in smoke_source
    for token in (
        '"pip"',
        '"sync"',
        '"--require-hashes"',
        '"--no-deps"',
        '"check"',
    ):
        assert token in smoke_source


def test_dependency_exceptions_are_machine_validated_and_time_bounded() -> None:
    manifest_path = ROOT / "evidence" / "security-exceptions.json"
    validator_path = ROOT / "scripts" / "verify_security_exceptions.py"
    assert manifest_path.is_file()
    assert validator_path.is_file()

    job = _workflow()["jobs"]["dependency-audit"]
    commands = _commands(job)
    verify_index = commands.index("scripts/verify_security_exceptions.py")
    audit_index = commands.index("pip-audit")
    assert verify_index < audit_index
    assert "evidence/security-exceptions.json" in commands
    assert '"$RUNNER_TEMP/runtime-lock.txt"' in commands
    assert ".github/workflows/tests.yml" in commands
    assert "--source-tree-root ." in commands


def test_pull_request_jobs_checkout_the_exact_head_and_verify_merge_boundary() -> None:
    workflow = _workflow()
    expected_ref = "${{ github.event.pull_request.head.sha || github.sha }}"
    for job_name, job in workflow["jobs"].items():
        checkout = next(
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["ref"] == expected_ref, job_name

    quality = workflow["jobs"]["quality-security"]
    checkout = next(
        step
        for step in quality["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["fetch-depth"] == 0
    boundary = next(
        step
        for step in quality["steps"]
        if step.get("name") == "Verify the exact source head and merge boundary"
    )
    assert boundary["env"]["EXPECTED_HEAD"] == expected_ref
    assert boundary["env"]["PR_BASE"] == "${{ github.event.pull_request.base.sha }}"
    for token in (
        'git diff --check "$PR_BASE" HEAD',
        'git merge-tree --write-tree "$PR_BASE" HEAD',
    ):
        assert token in boundary["run"]


def test_every_offline_pytest_gate_uses_process_tree_network_isolation() -> None:
    jobs = _workflow()["jobs"]
    for job_name in (
        "offline-tests",
        "checkpoint-regression",
    ):
        commands = _commands(jobs[job_name])
        isolation_index = commands.index("scripts/run_network_isolated.py --")
        pytest_index = commands.index("python -m pytest")
        assert isolation_index < pytest_index, job_name
        assert "--disable-socket" in commands, job_name


def _workflow_triggers(workflow: dict) -> dict:
    # PyYAML 1.1 parses the unquoted GitHub Actions key "on" as True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def test_ci_runs_on_main_pushes_and_every_pull_request() -> None:
    triggers = _workflow_triggers(_workflow())
    assert set(triggers) == {"push", "pull_request"}
    # Branch pushes other than main are covered by their pull request run.
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["pull_request"] in (None, {}), (
        "pull_request must not use branch or path filters"
    )


def test_mandatory_jobs_are_unconditional_and_fail_hard() -> None:
    jobs = _workflow()["jobs"]
    for job_name in REQUIRED_JOBS:
        job = jobs[job_name]
        assert "if" not in job, job_name
        assert "needs" not in job, job_name
        assert job.get("continue-on-error") in (None, False), job_name
        for step in job["steps"]:
            label = f"{job_name}: {step.get('name', step.get('uses', '<unnamed>'))}"
            assert "if" not in step, label
            assert step.get("continue-on-error") in (None, False), label


def test_dedicated_gate_modules_declare_their_marker() -> None:
    assert "pytestmark = pytest.mark.checkpoint" in (
        ROOT / "tests" / "test_kronos_regression.py"
    ).read_text(encoding="utf-8")
    assert "pytestmark = pytest.mark.package" in (
        ROOT / "tests" / "test_package_contract.py"
    ).read_text(encoding="utf-8")




def test_marker_partitions_are_exhaustive() -> None:
    jobs = _workflow()["jobs"]
    offline = " ".join(_commands(jobs["offline-tests"]).split())
    assert '-m "not checkpoint and not package"' in offline

    checkpoint = next(
        step
        for step in jobs["checkpoint-regression"]["steps"]
        if step.get("name") == "Run checkpoint parity from the verified snapshot"
    )
    checkpoint_command = " ".join(checkpoint["run"].split())
    assert "python -m pytest -m checkpoint" in checkpoint_command
    assert "tests/" not in checkpoint_command

    package = next(
        step
        for step in jobs["package-smoke"]["steps"]
        if step.get("name") == "Verify the wheel content contract"
    )
    package_command = " ".join(package["run"].split())
    assert "python -m pytest -m package" in package_command
    assert "tests/" not in package_command


def test_package_smoke_covers_the_advertised_python_range() -> None:
    job = _workflow()["jobs"]["package-smoke"]
    commands = _commands(job)
    assert '--python "${{ matrix.python-version }}"' in commands
    setup = next(
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert setup["with"]["python-version"] == "${{ matrix.python-version }}"
    upload = next(
        step
        for step in job["steps"]
        if step.get("name") == "Upload the verified wheel"
    )
    assert upload["with"]["name"] == (
        "kronos-wheel-python-${{ matrix.python-version }}"
    )


def test_package_marker_collection_uses_the_frozen_matrix_environment() -> None:
    job = _workflow()["jobs"]["package-smoke"]
    named_steps = {step.get("name"): step for step in job["steps"]}
    sync = named_steps["Recreate the locked environment"]
    verify = named_steps["Verify the wheel content contract"]
    sync_command = " ".join(sync["run"].split())
    verify_command = " ".join(verify["run"].split())
    assert 'uv sync --python "${{ matrix.python-version }}" --frozen --all-extras' in sync_command
    assert ".venv/bin/python -m pytest -m package" in verify_command
    assert job["steps"].index(sync) < job["steps"].index(verify)


def _rust_steps(job_name: str) -> dict[str, dict]:
    return {
        step.get("name", step.get("uses")): step
        for step in _workflow(RUST_WORKFLOW)["jobs"][job_name]["steps"]
    }


def _step_index(job_name: str, name: str) -> int:
    return list(_rust_steps(job_name)).index(name)


def test_rust_workflow_runs_for_rust_and_reference_changes_on_main_and_pull_requests() -> None:
    workflow = _workflow(RUST_WORKFLOW)
    triggers = _workflow_triggers(workflow)
    paths = ["rust/**", "model/**", "kronos_ops/rust_client.py", "kronos_ops/native_engine.py",
             "webui/native_forecast.py", "webui/app.py", "tests/test_webui_routes.py", "tests/test_rust_process_client.py",
             "tests/conftest.py", "scripts/run_network_isolated.py",
             "evidence/checkpoint-manifest.json", "pyproject.toml", "uv.lock",
             ".github/workflows/rust.yml"]
    assert triggers["push"]["branches"] == ["main"]
    for event in ("push", "pull_request"):
        assert set(paths).issubset(triggers[event]["paths"])
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] is True
    assert set(workflow["jobs"]) == RUST_JOBS
    expected_ref = "${{ github.event.pull_request.head.sha || github.sha }}"
    for job_name, job in workflow["jobs"].items():
        assert 0 < job["timeout-minutes"] <= 30, job_name
        assert job.get("continue-on-error") in (None, False), job_name
        checkout = next(
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["ref"] == expected_ref, job_name


def test_rust_checks_format_lint_and_unit_test_against_cpu_libtorch() -> None:
    workflow = _workflow(RUST_WORKFLOW)
    steps = _rust_steps("rust-checks")
    order = [
        "Install the pinned Rust toolchain",
        "Check formatting",
        "Fetch and verify the CPU libtorch when not cached",
        "Lint with clippy",
        "Run the unit tests",
    ]
    assert [_step_index("rust-checks", name) for name in order] == sorted(
        _step_index("rust-checks", name) for name in order
    )
    assert steps["Check formatting"]["run"] == "cargo fmt --check"
    assert steps["Lint with clippy"]["run"] == (
        "cargo clippy --release --locked --all-targets -- -D warnings"
    )
    # The parity tests need goldens; this job runs the unit tests only.
    assert steps["Run the unit tests"]["run"] == "cargo test --release --locked --lib --bins"

    # The build checks tch's ABI; CI must use the same torch release as the application.
    app = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    env = workflow["env"]
    assert "torch==" + env["TORCH_VERSION"] in app["project"]["dependencies"]
    assert env["TORCH_WHEEL_URL"].startswith(
        f"https://download-r2.pytorch.org/whl/cpu/torch-{env['TORCH_VERSION']}%2Bcpu-")
    assert re.fullmatch(r"[0-9a-f]{64}", env["TORCH_WHEEL_SHA256"])
    for job_name in RUST_JOBS:
        job_steps = _rust_steps(job_name)
        fetch = job_steps["Fetch and verify the CPU libtorch when not cached"]["run"]
        assert '"$TORCH_WHEEL_URL"' in fetch
        assert 'printf \'%s  %s\\n\' "$TORCH_WHEEL_SHA256" "$wheel" | sha256sum --check -' in fetch
        assert 'test ! -e "$LIBTORCH/lib/libtorch_cuda.so"' in fetch
        cache = job_steps["Restore the CPU libtorch"]
        assert "${{ env.TORCH_VERSION }}" in cache["with"]["key"]
        assert "${{ env.TORCH_WHEEL_SHA256 }}" in cache["with"]["key"]
        assert _step_index(job_name, "Restore the CPU libtorch") < _step_index(
            job_name, "Fetch and verify the CPU libtorch when not cached"
        )

    toolchain = tomllib.loads(
        (ROOT / "rust" / "rust-toolchain.toml").read_text(encoding="utf-8")
    )["toolchain"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", toolchain["channel"])
    assert {"rustfmt", "clippy"} <= set(toolchain["components"])


def test_rust_parity_regenerates_goldens_from_the_verified_snapshot() -> None:
    job = _workflow(RUST_WORKFLOW)["jobs"]["rust-parity"]
    assert job["needs"] == "rust-checks"
    # Goldens are written and compared on the same runner with the same thread count.
    assert job["env"]["OMP_NUM_THREADS"] == job["env"]["MKL_NUM_THREADS"]
    steps = _rust_steps("rust-parity")
    order = [
        "Recreate the locked environment",
        "Verify checkpoint and tokenizer evidence",
        "Write the Python goldens from the verified snapshot",
        "Compare the Rust engine with the goldens",
    ]
    assert [_step_index("rust-parity", name) for name in order] == sorted(
        _step_index("rust-parity", name) for name in order
    )
    assert "--frozen" in steps["Recreate the locked environment"]["run"]
    verify = " ".join(steps["Verify checkpoint and tokenizer evidence"]["run"].split())
    for token in (
        "scripts/verify_checkpoint_manifest.py",
        "--manifest evidence/checkpoint-manifest.json",
        '--snapshot-dir "$RUNNER_TEMP/checkpoint-snapshot"',
    ):
        assert token in verify
    goldens = steps["Write the Python goldens from the verified snapshot"]
    assert goldens["env"] == {"HF_HUB_OFFLINE": "1"}
    command = " ".join(goldens["run"].split())
    for token in (
        "rust/parity/make_goldens.py",
        '--out "$RUNNER_TEMP/parity-goldens"',
        "--devices cpu ",
        '--model-dir "$RUNNER_TEMP/checkpoint-snapshot/checkpoint"',
        '--tokenizer-dir "$RUNNER_TEMP/checkpoint-snapshot/tokenizer"',
    ):
        assert token in command
    compare = steps["Compare the Rust engine with the goldens"]
    assert compare["env"] == {"KRONOS_GOLDEN_DIR": "${{ runner.temp }}/parity-goldens"}
    assert compare["run"] == (
        "cargo test --release --locked --test parity -- --nocapture --test-threads=1"
    )


def test_rust_advisories_are_audited_without_exceptions() -> None:
    steps = _rust_steps("rust-checks")
    audit = steps["Audit Cargo.lock against the RustSec advisories"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", audit["env"]["CARGO_DENY_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{64}", audit["env"]["CARGO_DENY_SHA256"])
    assert '| sha256sum --check -' in audit["run"]
    assert 'cargo-deny" --locked check advisories' in audit["run"]
    assert _step_index("rust-checks", "Check formatting") < _step_index(
        "rust-checks", "Audit Cargo.lock against the RustSec advisories"
    )
    deny = tomllib.loads((ROOT / "rust" / "deny.toml").read_text(encoding="utf-8"))
    assert deny["advisories"]["ignore"] == []
    graph = steps["Verify archive dependency removal"]
    assert graph["working-directory"] == "rust"
    assert graph["run"] == "python3 verify_dependencies.py"
    manifest = tomllib.loads((ROOT / "rust" / "Cargo.toml").read_text())
    assert manifest["patch"]["crates-io"]["zip"] == {"path": "zip-disabled"}
    packages = tomllib.loads((ROOT / "rust" / "Cargo.lock").read_text())["package"]
    zip_packages = [p for p in packages if p["name"] == "zip"]
    assert len(zip_packages) == 1 and "source" not in zip_packages[0]
    assert not zip_packages[0].get("dependencies")
    assert not {"zstd", "zstd-safe", "zstd-sys", "aes", "bzip2", "flate2"}.intersection(
        p["name"] for p in packages)


def test_rust_json_client_gate_runs_the_compiled_worker_without_network() -> None:
    steps = _rust_steps("rust-parity")
    assert "--extra dev" in steps["Recreate the locked environment"]["run"]
    build = steps["Build the native JSON worker"]
    exercise = steps["Test real JSON process roundtrips with tiny checkpoints"]
    assert build["run"] == "cargo build --release --locked --bin kronos-rs"
    assert exercise["env"]["KRONOS_RUST_BIN"] == "${{ github.workspace }}/rust/target/release/kronos-rs"
    assert exercise["env"]["HF_HUB_OFFLINE"] == "1"
    command = " ".join(exercise["run"].split())
    assert "scripts/run_network_isolated.py --" in command
    assert "python -m pytest tests/test_rust_process_client.py --disable-socket" in command
    assert "--require-native-rust" in command
    for event in ("push", "pull_request"):
        paths = _workflow_triggers(_workflow(RUST_WORKFLOW))[event]["paths"]
        assert "tests/conftest.py" in paths
        assert "scripts/run_network_isolated.py" in paths
    assert _step_index("rust-parity", "Build the native JSON worker") < _step_index(
        "rust-parity", "Test real JSON process roundtrips with tiny checkpoints"
    )
