# Package Contract

The distribution is named `kronos-next`; its wheel file is
`kronos_next-<version>-py3-none-any.whl`. It is not published on PyPI, where
the name `kronos` belongs to an unrelated project. Install it from a source
checkout with `uv sync --frozen` (or `pip install .`).

New integrations may use the stable public namespace:

```python
from kronos_next import Kronos, KronosTokenizer, KronosPredictor, ForecastResult
```

These names alias the existing classes; they do not create subclasses or rename
checkpoint modules. Existing `from model import ...` code remains supported.
The facade still uses the legacy internal `model` package, so this is not a full
internal package relocation or a guarantee against another distribution that
also installs a package called `model`.

The `kronos-next` wheel supports the model core, the data and evaluation
helpers, and the local-checkpoint CUDA research workflow. It keeps the upstream
Kronos import package names and contains these import packages:

- `kronos_next` - stable public aliases for the core model, tokenizer, predictor,
  forecast result and model-class lookup.
- `model` - checkpoint-compatible Kronos model, tokenizer, and predictor code.
- `kronos_ops` - data contracts, checkpoint manifests, evaluation helpers, the
  Dukascopy connector, and the `kronos-research` study runner.
- `finetune_csv` - CSV preprocessing and CUDA trainers used by `kronos-research`.
- `finetune.utils` - training, adapter export, and exact-resume utilities. The
  top-level Qlib training scripts are not included.

The wheel exposes the console scripts declared in `pyproject.toml`. Its
supported interpreter range is Python 3.11 through 3.13 (`>=3.11,<3.14`). CI
builds, exact-lock installs, imports, and invokes every console script with
`--help` from outside the source checkout on each supported interpreter.
`kronos-forecast` runs the released small model on a visible NVIDIA GPU and
writes CSV to stdout; status and device information go to stderr. See the
[GPU quick start](../README.md#run-a-forecast-on-a-cloud-gpu).

Core installation no longer requires Matplotlib or Pillow. Plotting examples
and source-only Qlib visualizations use the explicit `plotting` extra:

```bash
uv sync --frozen --extra plotting
# Or, from a source checkout with pip:
pip install '.[plotting]'
```

`uv sync --frozen --all-extras` preserves the full development environment,
including plotting, ONNX and the web UI. `requirements.txt` mirrors the core
requirements, including Python-version markers. Plotting remains optional;
PyTorch is still a substantial runtime dependency.

## Dependency policy

`uv.lock` records exact versions and artifact hashes for reproducible development,
CI and wheel smoke tests. Install with `uv sync --frozen` when reproducing a run.
For library installs beside other packages, ancillary dependencies use bounded
ranges beginning at the tested, patched versions: einops, certifi, filelock,
fsspec, idna, PyYAML, tqdm and urllib3. CI separately resolves `lowest-direct`,
audits that resolved set, and runs the complete offline suite on each supported
Python. This checks declared direct minimums; it does not claim every combination
inside every range is numerically equivalent.

PyTorch, Hugging Face Hub, safetensors and the numerical preprocessing libraries
retain exact versions until broader compatibility has been measured. Python
3.11/3.12 retain NumPy 1.26.4 and pandas 2.2.2. Those releases lack Python 3.13
wheels, so Python 3.13 selects NumPy 2.3.5 and pandas 2.3.3. The latter combination
has its own offline, wheel, audit and pinned-checkpoint regression gates.
Changing NumPy's major version can change arithmetic promotion; cross-version
stochastic paths are not promised bit-identical. New NumPy-2 training resumes
bind NumPy and pandas versions explicitly, while NumPy-1 resume identities remain
unchanged. Use the original frozen runtime to continue an existing training run.

`kronos-dukascopy` adds a separate, opt-in acquisition boundary. The wheel
bundles its bridge, locked npm manifest, and private Linux process supervisor,
but not `node_modules`, Node test files, a browser, data, or credentials.
`runtime` prints the exact installation argv for that installation location.
Only an explicit npm install command installs the optional provider package;
only explicit `fetch` requests can acquire prices. Catalog inspection requires
the optional package but does not access provider prices. Importing existing
captures requires Python only.

The connector's controlled Node invocation requires Linux/WSL and Node.js 20+.
It runs the subreaper in a separate process so caller process/signal state is
unchanged; detached browser descendants are cleaned up on success, failure,
and timeout. The source-hash containment exception covers only the reviewed
literal Linux `prctl` setup, not arbitrary reflection or native calls.
See the [acquisition contract](data-dukascopy.md)
for authorization, bounded snapshots, raw timeframes, safe import limits,
and quote-liquidity semantics. Python imports and training remain offline.

## Source-only surfaces

The following directories remain available in a source checkout but are
source-only and are deliberately excluded from the wheel:

- The top-level `finetune` Qlib scripts depend on optional research packages.
  Only their shared `finetune.utils` package ships in the wheel.
- `webui` is a development demo with separate Flask and Plotly dependencies
  plus template assets. It is not a supported service or public deployment
  surface.

The browser surface still requires a checkout and its optional dependencies.
XAUUSD data, source-rights evidence, checkpoints, and study configuration are
external inputs, not bundled assets. The research CLI accepts an explicitly
supplied configuration; it never downloads these inputs or falls back to CPU
training. CSV trainer imports are exercised outside the checkout.

The wheel contains no broker execution and no public dashboard.

## Verification

Build the wheel from an exact clean Git `HEAD` tree and inspect its contract with:

```bash
python scripts/build_wheel.py --out-dir dist
python -m pytest tests/test_package_contract.py
```

The builder refuses to reuse an output directory that already contains a
`kronos-next` wheel. It reads allowlisted package bytes directly from Git `HEAD` blobs,
so untracked, ignored, symlinked, or dirty working-tree files cannot contaminate
the artifact. Every provenance read targets the repository explicitly, removes
inherited `GIT_*` state such as `GIT_DIR` and configuration injection, and
disables Git replacement objects. The reported commit, timestamp, tree records,
and blob bytes therefore come from one native repository object graph. It pins
`SOURCE_DATE_EPOCH` to the source commit timestamp and
normalizes staged file mtimes so repeated builds are byte-reproducible. External
`SOURCE_DATE_EPOCH` values cannot override that binding. The builder requires
`uv==0.11.21`, forces isolated PEP 517, and obtains the exact patched backend
versions declared in `pyproject.toml` without host uv/pip configuration,
credentials, caches, alternate indexes, Python downloads, or source overrides.
CI checks out the exact pull-request head rather than GitHub's synthetic merge
commit. Wheel-building tests carry the `package` marker and run only in the
dedicated package job because isolated PEP 517 intentionally fetches exact build
backends; the process-tree offline matrix excludes this marker. The package job
exports the hashed runtime dependency set from `uv.lock`, synchronizes a clean environment
to that exact set, installs the wheel with `--no-deps`, checks
dependency consistency, imports the model, `kronos_ops`, CSV and shared training packages outside the checkout,
and invokes every console script with `--help`.
