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

## Additional released pairs

`kronos_ops/checkpoint_registry.py` exposes immutable revision pins for all
three advertised models. The existing small manifest and numerical regression
fixtures remain unchanged. Two additional manifests use the same strict
two-role schema and authorization policy:

| Manifest | Predictor | Tokenizer |
| --- | --- | --- |
| `evidence/checkpoint-manifest-mini.json` | Kronos-mini | Kronos-Tokenizer-2k |
| `evidence/checkpoint-manifest-base.json` | Kronos-base | Kronos-Tokenizer-base |

The new artifact identities are:

| Repository | Revision | Expected weight SHA-256 |
| --- | --- | --- |
| `NeoQuasar/Kronos-mini` | `f4e68697d9d5aed55cef5c96aabc3376bcad9f81` | `a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c` |
| `NeoQuasar/Kronos-base` | `2b554741eca47781b64468546e77fef3e85130e6` | `abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83` |
| `NeoQuasar/Kronos-Tokenizer-2k` | `26966d0035065a0cae0ebad7af8ece35bc1fb51c` | `b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717` |

The authoritative inputs are the exact-revision Hub metadata APIs for
[mini](https://huggingface.co/api/models/NeoQuasar/Kronos-mini/revision/f4e68697d9d5aed55cef5c96aabc3376bcad9f81?blobs=true),
[base](https://huggingface.co/api/models/NeoQuasar/Kronos-base/revision/2b554741eca47781b64468546e77fef3e85130e6?blobs=true)
and [Tokenizer-2k](https://huggingface.co/api/models/NeoQuasar/Kronos-Tokenizer-2k/revision/26966d0035065a0cae0ebad7af8ece35bc1fb51c?blobs=true),
plus the exact committed files and LFS pointers linked in
`evidence/checkpoint-registry-sources.json`.

Those source observations were acquired on 2026-12-06 over normal TLS. The
revision returned by each API matched the requested full commit, and every
small file and LFS pointer matched its Git blob ID. Downloaded `.gitattributes`,
`README.md` and `config.json` bytes were hashed with SHA-256. The expected weight
hash and size come from each committed LFS pointer and agree with Hub metadata.
Weight payloads were not downloaded during this source acquisition, so the
record explicitly sets `weight_payloads_verified: false`. Its `metadata_hash`
binds the observations; it is not a checkpoint-verification receipt.

The additional `checkpoint-registry` CI job runs the existing verifier on
both manifests, downloading and hashing every complete artifact before issuing
receipts. It uploads only those JSON receipts. Numeric reference parity remains
scoped to the small/base-tokenizer pair. All manifests retain the existing
research/provenance policy; artifact integrity makes no forecast-quality claim.

To perform the same full-byte verification manually, choose fresh output and
snapshot paths and run, for example:

```bash
python scripts/verify_checkpoint_manifest.py \
  --manifest evidence/checkpoint-manifest-mini.json \
  --output /tmp/kronos-mini-verification.json \
  --snapshot-dir /tmp/kronos-mini-snapshot
```

This uses the same anonymous, environment-isolated Hub transport described
below. A network failure leaves the verification incomplete; source metadata
alone never substitutes for its receipt.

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
