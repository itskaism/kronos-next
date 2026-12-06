# Checkpoint Evidence Gate

This document is the canonical contract for the exact checkpoint and tokenizer
used by the regression gate. It separates three questions that must not be
collapsed:

1. **Integrity:** did CI resolve the intended immutable Hub revisions and hash
   every file at those revisions?
2. **Declared license evidence:** does the exact model card still declare the
   license recorded in the manifest?
3. **Authorization:** has an independent review cleared weights, tokenizer,
   training data, redistribution, and leakage claims?

The first two can pass while the third remains blocked.

## Tracked manifest

`evidence/checkpoint-manifest.json` pins the complete file set at these exact
Hugging Face revisions:

| role | repository | revision | weight SHA-256 |
| --- | --- | --- | --- |
| checkpoint | `NeoQuasar/Kronos-small` | `901c26c1332695a2a8f243eb2f37243a37bea320` | `b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020` |
| tokenizer | `NeoQuasar/Kronos-Tokenizer-base` | `0e0117387f39004a9016484a186a908917e22426` | `59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee` |

Each entry also pins `.gitattributes`, `README.md`, and `config.json`, including
size and SHA-256. Hashing the model card is required because it is the evidence
source for the declared `license: mit` metadata.

## Conservative legal and provenance status

The exact model cards declare `license: mit`. This receipt records that hosted
declaration; it does **not** convert a source-repository license into an
independent legal opinion about model weights, tokenizer weights, constituent
market data, or the pretraining corpus.

The model cards describe an aggregate corpus of over 12 billion K-line records
from over 45 global exchanges, but do not disclose the constituent datasets,
their licenses, or a corpus time window. Therefore the tracked policy remains:

- `research_use_only=true`;
- `checkpoint_promotion_authorized=false`;
- `redistribution_authorized=false`;
- `no_leakage_claim=false`.

These flags are fail-closed. Integrity verification does not flip them.

## CI sequence

The checkpoint job must run in this order:

1. `scripts/verify_checkpoint_manifest.py` queries exact Hub revisions, checks
   the complete remote file set and API model-card license declaration, copies
   exact allowlisted files into a private ephemeral snapshot while hashing the
   same open streams, parses the hashed `README.md` YAML front matter, requires
   both license observations to agree, and writes a deterministic receipt. Front
   matter rejects duplicate keys, every YAML alias or merge key (including tagged
   merge keys), and recursive structures before loading. Hub access is anonymous
   and pinned to `https://huggingface.co`; its dedicated HTTP session does not
   inherit proxy, netrc, CA-bundle, endpoint, token, or TLS key-log settings from
   the runner environment. `SSLKEYLOGFILE` is suppressed during client creation,
   metadata calls, and downloads, then restored. Native Xet and `hf_transfer`
   download paths are disabled for the scoped observation, so alternate transports
   cannot reintroduce those runner settings.
2. The four checkpoint regression tests re-hash every snapshot file against both
   manifest and receipt, then load the model/tokenizer from absolute local
   directories with strict state-dict matching. They run with
   `HF_HUB_OFFLINE=1`, `UV_OFFLINE=1`, process-tree network namespace isolation,
   and pytest socket blocking as defense in depth. They never resolve a repo ID
   or read the mutable Hub cache.
3. CI uploads the small JSON receipt only. It must never upload checkpoint or
   tokenizer weights as a workflow artifact.

The Linux isolation runner requires `sudo`, `unshare`, `setpriv`, `ip`, `sh`,
and `env`. It enables loopback only inside the new network namespace so local
DDP rendezvous can operate, then restores the caller's UID/GID/groups and sets
`no-new-privs` before running the command. External interfaces remain absent.
Both the runner and its child verify that only `lo` is visible; regression
checks cover local TCP transfer, blocked external connectivity, and zero
effective capabilities. This is network isolation, not a filesystem sandbox
for untrusted donor code.

The network adapter lives under `scripts/`; the canonical validator and receipt
builder live in `kronos_ops/checkpoint_manifest.py` and are stdlib-only. The
validator performs no I/O, model loading, or network access. Manifest paths are
portable canonical POSIX-relative paths; absolute paths, traversal, backslashes,
and drive/URI colons are rejected before any Hub call. Snapshot files are mode
`0400`, remain under `$RUNNER_TEMP`, and are never uploaded.

## Pretraining corpus window

The exact Kronos model cards do not disclose the date window of the
pretraining corpus. This checkpoint receipt does not fabricate one; it records
the unresolved condition explicitly and keeps promotion and leakage
authorization false.
