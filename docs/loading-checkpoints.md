# Loading checkpoints without reaching huggingface.co

`Kronos.from_pretrained` and `KronosTokenizer.from_pretrained` come from
`huggingface_hub`. Given a repository id such as `NeoQuasar/Kronos-small`, they
look in the local Hugging Face cache and download from huggingface.co what is
missing. This page shows how to load the released checkpoints when that
website is slow, blocked or not reachable at all, and what each error message
means.

The local-folder and cache behavior below was tested on Linux on 2026-12-06
with `huggingface_hub` 0.33.1 (the version `uv.lock` pins), inside the project's
virtual environment, from the repository root. The expanded revision registry
has separate [source observations and artifact checks](checkpoint-evidence.md#additional-released-pairs).
Other `huggingface_hub` versions may name commands or messages differently.

## Released checkpoints and their pairs

A predictor only reads the tokens of the tokenizer it was trained with. Load
these pairs together:

| Predictor | Tokenizer | Context |
| --- | --- | --- |
| `NeoQuasar/Kronos-mini` | `NeoQuasar/Kronos-Tokenizer-2k` | 2048 bars |
| `NeoQuasar/Kronos-small` | `NeoQuasar/Kronos-Tokenizer-base` | 512 bars |
| `NeoQuasar/Kronos-base` | `NeoQuasar/Kronos-Tokenizer-base` | 512 bars |

## Repository id or local folder

`from_pretrained` accepts either:

- **A repository id**, `owner/name`. It is resolved through the cache and,
  unless you are offline, through huggingface.co.
- **A path to an existing folder**. Nothing is downloaded; the files are read
  from the folder. A relative path is relative to the directory you start
  Python from. A path that does not exist is not treated as a folder: it is
  passed on as a repository id and rejected (see [errors](#error-messages)).

A valid local folder contains two files:

- `config.json`, the settings of that checkpoint's class;
- `model.safetensors`, its weights.

`README.md`, `.gitattributes` and a `.cache` subfolder may be present but are
not needed. With `huggingface_hub` 0.33.1 a local folder that has only
`pytorch_model.bin` and no `model.safetensors` is refused.

Pass `strict=True` so that weights that do not fit the class fail instead of
leaving part of the model untrained:

```python
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("./checkpoints/Kronos-Tokenizer-base", strict=True)
model = Kronos.from_pretrained("./checkpoints/Kronos-small", strict=True)
predictor = KronosPredictor(model, tokenizer, max_context=512)
```

## Download once into a folder

On a machine that can reach huggingface.co:

```bash
huggingface-cli download NeoQuasar/Kronos-small --local-dir ./checkpoints/Kronos-small
huggingface-cli download NeoQuasar/Kronos-Tokenizer-base --local-dir ./checkpoints/Kronos-Tokenizer-base
```

The same from Python:

```python
from huggingface_hub import snapshot_download

snapshot_download("NeoQuasar/Kronos-small", local_dir="checkpoints/Kronos-small")
snapshot_download("NeoQuasar/Kronos-Tokenizer-base", local_dir="checkpoints/Kronos-Tokenizer-base")
```

Each folder then holds `config.json` and `model.safetensors`. Copy the
`checkpoints` folder to any machine and load it with the folder paths shown
above; no network is used. To pin the exact files, add
`--revision <commit>` (or `revision="<commit>"`); the commits the web UI uses
are listed [below](#the-web-ui).

## Use the cache offline

Loading by repository id once while online fills the cache, by default
`~/.cache/huggingface/hub`, or `$HF_HOME/hub` when `HF_HOME` is set. You can
also fill it without loading:

```bash
huggingface-cli download NeoQuasar/Kronos-small
huggingface-cli download NeoQuasar/Kronos-Tokenizer-base
```

From then on, set `HF_HUB_OFFLINE=1` and keep using the repository ids.
`huggingface_hub` then reads the cached files and does not try to download:

```bash
HF_HUB_OFFLINE=1 python -c "
from model import Kronos, KronosTokenizer
tokenizer = KronosTokenizer.from_pretrained('NeoQuasar/Kronos-Tokenizer-base', strict=True)
model = Kronos.from_pretrained('NeoQuasar/Kronos-small', strict=True)
print('loaded')"
```

To see what the cache holds:

```bash
huggingface-cli scan-cache
```

Each repository is a folder such as `models--NeoQuasar--Kronos-small` with
`blobs/`, `refs/` and `snapshots/<commit>/`. The files in a snapshot folder are
symlinks into `blobs/`. To move a cache to an offline machine, copy those
repository folders with a command that keeps symlinks, for example
`cp -a`, into `$HF_HOME/hub` (or `~/.cache/huggingface/hub`) there. A copied
cache loaded offline in our test.

You can also pass a snapshot folder itself as a local folder, for example
`~/.cache/huggingface/hub/models--NeoQuasar--Kronos-small/snapshots/<commit>`.
The ONNX exporter accepts these folders too; see [onnx.md](onnx.md).

Without `HF_HUB_OFFLINE=1`, a machine that cannot reach the Hub still loaded
files that were already cached in our test (with `HF_ENDPOINT` pointed at an
address nothing listens on); files that were not cached failed with the
`no usable config.json` error below.

## A mirror endpoint

`HF_ENDPOINT` replaces `https://huggingface.co` as the address
`huggingface_hub` downloads from:

```bash
HF_ENDPOINT=https://your-mirror.example python your_script.py
```

**This recipe is untested.** We verified that `huggingface_hub` 0.33.1 uses
the address in `HF_ENDPOINT` (an unreachable address made downloads fail), but
we had no working mirror: from the maintainers' network, `hf-mirror.com`
answered requests for the Kronos files with an HTTP 308 redirect to
huggingface.co, and the load then failed with the `no usable config.json`
error. If a mirror works for you, the rest of this page applies unchanged.

## The web UI

The web UI loads hub models by repository id. `PINNED_HUB_REVISIONS` in
`kronos_ops/checkpoint_registry.py` pins every advertised model and tokenizer
to a full commit:

| Repository | Commit |
| --- | --- |
| `NeoQuasar/Kronos-mini` | `f4e68697d9d5aed55cef5c96aabc3376bcad9f81` |
| `NeoQuasar/Kronos-small` | `901c26c1332695a2a8f243eb2f37243a37bea320` |
| `NeoQuasar/Kronos-base` | `2b554741eca47781b64468546e77fef3e85130e6` |
| `NeoQuasar/Kronos-Tokenizer-2k` | `26966d0035065a0cae0ebad7af8ece35bc1fb51c` |
| `NeoQuasar/Kronos-Tokenizer-base` | `0e0117387f39004a9016484a186a908917e22426` |

Library callers can use the same immutable mapping explicitly:

```python
from model import Kronos
from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS

repo_id = "NeoQuasar/Kronos-mini"
model = Kronos.from_pretrained(repo_id, revision=PINNED_HUB_REVISIONS[repo_id], strict=True)
```

The Hub mixin's default behavior is unchanged when callers omit `revision`.
Custom local checkpoint folders continue to work. Pinning identifies files;
the separate evidence verifier checks their bytes and creates integrity receipts.

Offline, a pinned model loads only when the cache holds that exact commit.
To prepare a cache for the web UI's Kronos-small offline:

```bash
huggingface-cli download NeoQuasar/Kronos-small --revision 901c26c1332695a2a8f243eb2f37243a37bea320
huggingface-cli download NeoQuasar/Kronos-Tokenizer-base --revision 0e0117387f39004a9016484a186a908917e22426
cd webui
HF_HUB_OFFLINE=1 KRONOS_WEBUI_OPEN_BROWSER=false python run.py
```

Two consequences we observed:

- A download by commit does not record `main`. With only the two commands
  above, `Kronos.from_pretrained("NeoQuasar/Kronos-small")` without a
  revision fails offline; download once without `--revision` as well if you
  need both.
- On 2026-12-06, `main` of both pinned repositories pointed at the pinned
  commits, so a cache filled from `main` also served the pinned load. If
  `main` moves later, a cache filled from `main` no longer contains the
  pinned commit.

When a load fails, the web UI reports only
`Model loading failed. Check the private server configuration.`; the cause
is printed in the terminal running the server, for example
`config.json not found on the HuggingFace Hub: ...`.

## Error messages

Add `HF_HUB_VERBOSITY=info` to the command to see why a download failed; the
line starting with `config.json not found` names the cause.

**`huggingface_hub.errors.HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': './checkpoints/Kronos-Tokenizer-2k'. Use `repo_type` argument if needed.`**
The path does not exist from the directory Python was started in, so it was
read as a repository id. Check the spelling, start Python from the right
directory, or use an absolute path.

**`FileNotFoundError: Kronos: no usable config.json for 'NeoQuasar/Kronos-smal' (settings not found: s1_bits, s2_bits, ...). The checkpoint was not downloaded, the path is wrong, or it belongs to another class; ...`**
No `config.json` for that class could be read. The causes, and what
`HF_HUB_VERBOSITY=info` or the warning before it shows:

- The folder exists but has no `config.json`. The warning
  `config.json not found in <folder>` comes first.
- Offline (`HF_HUB_OFFLINE=1`), or the Hub or mirror cannot be reached, and
  the cache does not hold this repository at the requested revision. The info
  line reads `An error happened while trying to locate the file on the Hub
  and we cannot find the requested files in the local cache.` This includes
  loading `main` from a cache that was filled only by commit.
- The repository id is misspelled or not public. The info line reads
  `401 Client Error`.
- A predictor was loaded with `KronosTokenizer`, or a tokenizer with
  `Kronos`. The list of missing settings is shorter than the full list, for
  example `settings not found: d_in, n_enc_layers, n_dec_layers, beta,
  gamma0, gamma, zeta, group_size` for a predictor passed to
  `KronosTokenizer`. Swap the two ids.

**`FileNotFoundError: No such file or directory: ./checkpoints/Kronos-mini/model.safetensors`**
The folder has a `config.json` but no `model.safetensors`. Download the
weights into the same folder.

**`RuntimeError: Error(s) in loading state_dict for Kronos:`** followed by
lines such as `Missing key(s) in state_dict: ...`. `config.json` and
`model.safetensors` come from different checkpoints. Put the two files of one
checkpoint in one folder.

**`ValueError: Kronos-small was released with Kronos-Tokenizer-base, not with Kronos-Tokenizer-2k: a predictor reads only the tokens of its own tokenizer`**
The web UI, the examples and the fine-tuning scripts refuse a predictor and
tokenizer that were not released together. Use a pair from the
[table](#released-checkpoints-and-their-pairs). The check is
`kronos_ops.checkpoint_pairing.require_pair` if you want it in your own code.

These loading failures are the largest group of upstream reports
(shiyu-coder/Kronos issues 11, 17, 47, 62, 103, 113, 122, 123, 146, 164,
165, 180, 195 and 240).

## Exported model/tokenizer pairing

Predictor training writes a `checkpoint_pairing` declaration into the existing
`training_options.json`. It binds the **exported** model (including merged LoRA
weights) to the frozen tokenizer's named tensors and explicit constructor settings.
Keep that sidecar with `config.json` and `model.safetensors`.

Local `from_pretrained(..., strict=True)` and `load_local_checkpoint` verify the
loaded model state/config against the declaration. `KronosPredictor` construction
then checks the supplied tokenizer, including same-width tokenizers with different
weights or settings. ONNX export checks the pair before writing a bundle. These
checks happen at loading/construction; callers must construct a new predictor if
they replace or mutate its tokenizer. They do not add per-forecast hashes or
change forecast metadata, validation policy, or exact-resume identities.

Legacy checkpoints without a declaration remain supported. Schema 1 declarations
bind state only; schema 2 also binds constructor config. A sidecar is an integrity
check against the stated pair, not authentication of the publisher or a forecast
quality claim. Loading by Hub ID does not automatically fetch this optional
sidecar: use a local export or snapshot containing it when pairing is required.

## Optional ModelScope downloads

Install the optional provider with `pip install 'kronos-next[modelscope]'`, then:

```python
from kronos_ops.modelscope_loader import load_modelscope_pair
from kronos_next import KronosPredictor

model, tokenizer = load_modelscope_pair("Kronos-small", cache_dir="./modelscope-cache")
predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
```

The loader also accepts `Kronos-mini` and `Kronos-base` and selects their released
tokenizer automatically. It downloads only `config.json` and `model.safetensors`
from `AI-ModelScope`, then checks every byte against the pinned Hugging Face
manifest's sizes and SHA-256 hashes. A mirror mismatch is refused before loading.
The optional ModelScope Hub SDK is imported only in a download worker when this
function is called; ordinary installs do not need it. The worker uses the public
`https://modelscope.cn` endpoint anonymously, without stored login credentials.
Cloud metadata and peer-region acceleration probes are disabled in the worker's
environment, without changing the caller's environment. No model-card code or
pickle checkpoint is executed.

`model_revision` and `tokenizer_revision` default to ModelScope's `master`; these
are download selectors, while the expected content hashes remain fixed. An
updated mirror may therefore be rejected until it provides the pinned bytes.
The function uses private temporary copies for loading and requires temporary
disk space for the pair. It returns CPU eval-mode models; select the inference
device through `KronosPredictor`. Mirror reachability is network-dependent; the
hash checks do not certify the mirror publisher or forecast quality.

On 2026-12-07 the Small/base-tokenizer pair was downloaded through ModelScope Hub
SDK 0.7.3 and loaded strictly on CPU. All four config/weight files matched the
pinned sizes and SHA-256 values. See
[`evidence/modelscope-small-verification.json`](../evidence/modelscope-small-verification.json)
for the source hashes, versions and command. Mini/base hash tables are checked
against their committed manifests offline; those two pairs were not fetched in
this live check. The SDK still follows ordinary provider/CDN redirects; disabling
its cloud-region probes is not a guarantee about every possible redirect target.
