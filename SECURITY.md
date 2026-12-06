# Security policy

## Supported versions

Only the latest commit on `main` receives security fixes. kronos-next has no
release branches.

## Reporting a vulnerability

Report vulnerabilities privately through the
[security advisory form](https://github.com/itskaism/kronos-next/security/advisories/new).
Only the maintainers can see a report sent this way. Do not open a public
issue, pull request or discussion for an unfixed vulnerability.

Include the affected file or component, the commit you tested, steps to
reproduce, and what an attacker gains. The maintainers reply in the advisory
thread and coordinate the fix and its disclosure there.

## Scope notes

**Dataset files.** The Qlib fine-tuning pipeline stores datasets and
predictions as data-only NumPy `.npz` archives, read with object arrays
refused. Old pickle files are refused; the opt-in
`python -m finetune.convert_legacy_dataset` unpickles them and must only be
used on files you created yourself. A way to make the training or backtest
scripts run code from a dataset file is in scope.

**Checkpoints.** Exact-resume state and the ONNX export read PyTorch state
with `torch.load(..., weights_only=True)`. Recovery and ONNX bundles carry
content digests, which detect changed files but do not prove who made them.
Load checkpoints and bundles only from sources you trust. Bypasses of
`weights_only` loading or of the digest checks are in scope.

**Web UI.** The web UI binds to `127.0.0.1` with Flask debug mode off, and
enables CORS only for origins listed in `KRONOS_CORS_ORIGINS`. It has no
authentication. Running it on `0.0.0.0` or behind a public proxy is outside
the supported setup; see [webui/README.md](webui/README.md). Problems that
affect the default local setup, such as cross-site requests from a browser on
the same machine, are in scope.

**File paths.** The web UI and the data tools accept file and directory paths.
The web UI keeps file access inside its configured data directory
(`webui/safe_files.py`) and omits symlinks that point outside it. Path
traversal, symlink escapes, or writes outside the configured directories are
in scope.

**Dependencies.** CI audits every locked dependency with `pip-audit` and fails
on any known advisory. Reviewed exceptions, if any, are listed in
[docs/security-exceptions.md](docs/security-exceptions.md).
