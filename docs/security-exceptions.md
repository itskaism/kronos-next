# Dependency Security Exceptions

Dependency audit exceptions are exact, temporary, and fail closed.
`evidence/security-exceptions.json` is the machine-readable source of truth for
advisory IDs, locked/fixed versions, and review deadlines; CI validates it
against this document, each exported runtime lock, and the workflow ignore set
before `pip-audit`. The standalone verifier parses the manifest strictly and
rejects duplicate object keys, non-finite numbers, and float overflow without
importing the project package. Any new advisory still fails the audit job.

**There are currently no active exceptions.** `pip-audit` runs with no
`--ignore-vuln` flags, so any advisory against a locked dependency fails the
audit job outright. This is the intended steady state, not a gap.

## Current dependency baseline (2026-12-07)

Python 3.11–3.13 is supported. The patched Pillow and filelock releases require
Python 3.11 or newer; Python 3.10 is no longer part of the runtime or CI contract.
The lock pins certifi `2026.10.23`, filelock `4.3.0`, fsspec `2026.9.0`,
Pillow `13.0.0`, setuptools `84.2.1`, urllib3 `2.8.0`, and optional ONNX `1.22.0`.
These upgrades replace vulnerable versions without adding advisory exceptions.

Dependency auditing includes every declared extra, not only the base runtime.
The auditor runs on the matrix interpreter, and Bandit runs on Python 3.11;
an unsupported host Python must not silently change the audit configuration.
The locked and direct-minimum environments are audited for every supported
interpreter in CI. This is an advisory-database result, not a proof of absence
of vulnerabilities or permission to load untrusted models.

## Retired exceptions

### GHSA-rrmf-rvhw-rf47 - PyTorch (retired 2026-08-05)

- Was: `torch==2.11.0`, patched in `2.13.0`. Local memory corruption through
  `torch.jit.script`; GitHub rated the reviewed advisory Low severity.
- Removal gate as written: *"A framework upgrade must reproduce all four pinned
  checkpoint regression tests before changing the lock."*
- Evidence the gate was met: `scripts/verify_checkpoint_manifest.py` produced a
  verification receipt from the pinned revisions, and `pytest -m checkpoint`
  reported **4 passed** under `torch==2.13.0`. A control run under the previous
  `torch==2.11.0` also reported **4 passed**, confirming that parity survives
  the upgrade rather than the pins having gone stale — a run where both sides
  failed would have proved nothing.
- **Scope of that evidence.** The receipt records
  `research_use_only: true` with `checkpoint_promotion_authorized: false`,
  `redistribution_authorized: false` and `no_leakage_claim: false`. It proves
  parity for the four pinned fixtures at the repository's recorded tolerance,
  and nothing else; it does not prove bit-identical behavior for every
  stochastic path or rerun the full volatility benchmark. It is not promotion
  clearance, not a redistribution licence, and not a leakage claim;
  those remain ungranted and are prerequisites for any release. No checkpoint
  bytes enter this repository — the snapshot is written to a temporary
  directory and stays untracked.
- **Containment retained.** `source_containment` still forbids the `torch.jit`
  API namespace under `kronos_ops` and `model`, with exact-byte reviewed
  allowlists for reflection primitives. The advisory made that rule urgent but
  did not create it; retiring the advisory while dropping the rule would
  silently widen the allowed API surface.

The current exact-byte reflection review also covers native predictor dispatch,
canonical forecast summaries, and the optional ONNX loader. Native lookups use
literal attribute names; receipt summaries select only `raw_paths` and
`repaired_paths`. ONNX dependency imports have only literal `onnx` /
`onnxruntime` callers, and signature inspection selects one of the two local
model classes. Checkpoint loading in `model/kronos.py` reads the parameter names
of the model class's own constructor through `inspect.signature` to report
settings a `config.json` did not supply; no checkpoint or configuration value
selects the inspected object. New lazy exports remain restricted to literal module/name
mappings. These are source-specific reviews, not blanket reflection permission
or a new advisory exception; forbidden-API checks still run on reviewed files.
The source rule does not claim to inspect dependency-internal implementation
paths such as the ONNX exporter's tracing machinery.

Research-plan provenance resolves only its literal module inventory and the
literal `torch`, `numpy`, and `pandas` distribution names. Checkpoint stability
checks read five literal `os.stat_result` fields; configuration cannot choose an
attribute or import target. Their exact source bytes are reviewed in the same
registry, without relaxing forbidden-API or source-drift checks.

The optional Dukascopy process owner has a separate exact-byte review for two
literal Linux `prctl` operations: child-subreaper ownership and a parent-death
signal. It runs in a private subprocess, adopts detached descendants and reaps
them during cleanup; it does not alter the importing application's process
state. Its configuration cannot select a native library or function. The
review does not grant general-purpose `ctypes` access.

### PYSEC-2026-3447 - Setuptools (retired 2026-08-05)

- Was: `setuptools==81.0.0`, constrained below 82 by `torch==2.11.0`; patched in
  `83.0.0`. Unicode-normalization bypasses in source-distribution exclude rules
  on macOS APFS/HFS+ — never reachable from this Linux-only build path.
- Removal gate as written: *"disappears with the patched Torch upgrade or a
  corrected Torch dependency constraint."* The Torch upgrade lifted the `<82`
  constraint, so the runtime copy was upgraded to `83.0.0`, matching the
  isolated build backend at that retirement.

## Adding a new exception

Exceptions must not be broadened to package names or severities. Updating an
identifier, deadline, containment claim, or removal gate requires review of this
document and the corresponding CI command in the same change.

A new exception is a coordinated edit across all of:

1. `evidence/security-exceptions.json` — the entry plus its recomputed
   `manifest_hash`
2. `scripts/verify_security_exceptions.py` — `_EXPECTED_EXCEPTIONS`
3. `.github/workflows/tests.yml` — the matching `--ignore-vuln` flag
4. this document — a section whose tokens match the manifest exactly
5. `tests/test_security_exceptions.py` — the asserted `exception_ids`
6. `tests/test_ci_contract.py` — workflow/manifest agreement
7. `pyproject.toml` and `uv.lock` — the runtime lock cross-check

The verifier enforces agreement between all seven; a change to any one of them
alone fails closed.

The checkpoint-pairing reader uses one literal `getattr(model,
"_checkpoint_pairing", None)` to read the optional local declaration. No sidecar
value selects an attribute, function or import. Its exact source hash is reviewed
alongside the native and strict local loader changes. Constructor identity uses
the native classes' explicit `checkpoint_config()` API, not mixin internals.
