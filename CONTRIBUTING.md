# Contributing to kronos-next

Bug reports, fixes, documentation and evaluations are welcome. Questions about
using the model belong in
[Discussions](https://github.com/itskaism/kronos-next/discussions); security
problems go through the private process in [SECURITY.md](SECURITY.md).

The project is written in English: issues, pull requests, code comments and
documentation.

## Set up

You need Python 3.11, 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/itskaism/kronos-next.git
cd kronos-next
uv sync --frozen --all-extras
```

This installs the locked dependencies, the `dev` tools (pytest and pytest-xdist) and the
optional `onnx` and `webui` extras into `.venv`.

## Run the tests

Run the offline suite before opening a pull request. Sockets are disabled, so
a test that reaches for the network fails. The suite runs in parallel on
[pytest-xdist](https://pytest-xdist.readthedocs.io/) workers:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -m "not checkpoint and not package" --disable-socket -n auto --dist worksteal
```

`-n auto` starts one worker per CPU; use `-n 4` to leave cores free. Each
worker gets an equal share of the CPU threads for PyTorch (`tests/conftest.py`
sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` unless you set them yourself), so
the workers do not oversubscribe the machine. `--dist worksteal` lets idle
workers take queued tests from busy ones, which matters because a few training
tests take far longer than the rest. Leave out `-n auto --dist worksteal` to
run serially, for example under a debugger.

CI runs the same command inside a network namespace that has only loopback
(`scripts/run_network_isolated.py`, which needs Linux and passwordless `sudo`).

Tests must not need the network. Tests marked `checkpoint` compare the code
against pinned upstream checkpoints, and tests marked `package` build a wheel;
CI runs them in separate jobs. You can skip them locally unless your change
touches the model, checkpoint loading or packaging.

While you work, run the tests for the files you changed, for example
`.venv/bin/python -m pytest tests/test_core_forecast.py`.

## Build and test the Rust engine

The Rust inference engine lives in `rust/`; [rust/README.md](rust/README.md)
describes it in full. In short:

- It needs libtorch 2.11.0 exactly (`tch` 0.24.0 refuses any other version),
  which the project environment's torch 2.13 is not. Install torch 2.11.0 in a
  separate virtual environment outside the repository, set `LIBTORCH` to its
  `torch` folder and leave `LIBTORCH_USE_PYTORCH` unset. The CPU-only wheel
  (`--index-url https://download.pytorch.org/whl/cpu`) is enough when you do
  not need CUDA.
- `rust/rust-toolchain.toml` pins the Rust toolchain; `rustup toolchain install`
  run in `rust/` installs it.
- Before opening a pull request that touches `rust/`, run from `rust/`:

  ```bash
  cargo fmt --check
  cargo clippy --release --locked --all-targets -- -D warnings
  cargo test --release --locked --lib --bins
  ```

- The parity tests (`cargo test --release --test parity`) compare the engine
  with golden tensors that `rust/parity/make_goldens.py` writes from the pinned
  checkpoints; the README's "Parity tests" section has the commands.

## Pull requests

- One logical change per pull request. A bug fix, a refactor and a new
  feature are three pull requests.
- Fill in the template: what changed, why, and how you verified it. Say which
  commands you ran and what they printed; "tests pass" alone is not enough.
- Add or update tests for behaviour you change. A bug fix should come with a
  test that fails without it.
- Update the documentation when user-visible behaviour changes, and add a line
  to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md).
- If you port a fix from an upstream
  [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) issue or pull
  request, link it and credit its author.

AI-assisted pull requests are welcome when the author has read every changed
line and run the checks. You are responsible for the change either way.

## Claims about forecast quality

A pull request or issue that says a change makes forecasts better (or worse)
must include:

- the exact command that produced the numbers, runnable from a clean checkout;
- a description of the data: instrument, timeframe, period, source and how the
  train, validation and test ranges were split;
- the same metric for a persistence (last-close) forecast on the same origins.

Without a persistence baseline, a forecast metric cannot be interpreted. The
[evaluation report form](https://github.com/itskaism/kronos-next/issues/new?template=evaluation_report.yml)
asks for these details.

## CI

The `tests` workflow runs on every pull request and on every push to `main`:
the offline suite on Python 3.11, 3.12 and 3.13, checkpoint parity against pinned
upstream revisions, a clean wheel build and install, dependency audits and
workflow linting.

The `rust` workflow runs when a pull request or a push to `main` changes
`rust/`, the Python model under `model/`, the checkpoint manifest, the locked
environment or the workflow itself: formatting, the RustSec advisory audit of
`rust/Cargo.lock` (exceptions in `rust/deny.toml`), clippy and the unit tests
against a CPU-only libtorch, then the parity tests against goldens written on
the same runner.

A few files under `model/` and `kronos_ops/` use reflection, and
`scripts/verify_security_exceptions.py` pins their SHA-256
(`_REVIEWED_REFLECTION_FILES`). If you edit one of them, the dependency audit
and `tests/test_security_exceptions.py` fail with "reviewed reflection file
hash mismatch" until you replace its hash there. Before you do, check that your
change adds no new dynamic `getattr`, `importlib`, `inspect`, `vars` or
`__import__` use; the same script rejects unreviewed reflection in those two
packages.

## Licence

kronos-next is under the [MIT License](LICENSE). By contributing, you agree
that your contribution is released under the same licence. There is no
contributor licence agreement.

## Conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
