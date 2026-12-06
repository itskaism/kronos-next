# Optional ONNX inference

Install the optional `onnx` extra, then export trusted local checkpoints:

```bash
uv sync --frozen --extra onnx
python scripts/export_onnx.py \
  --tokenizer /path/to/local/tokenizer \
  --model /path/to/local/model \
  --output /path/to/new/onnx-bundle --verify
```

The bundle contains encode, s1, s2, and decode graphs. Load it explicitly:

```python
from model.onnx_backend import load_onnx_bundle

tokenizer, model = load_onnx_bundle(
    "/path/to/onnx-bundle", provider="CPUExecutionProvider"
)
predictor = KronosPredictor(model, tokenizer, device="cpu")
```

This is an optional CPU **inference** backend, not CPU training. It has no KV
cache or silent provider fallback. Loading validates graph/config/state
inventories and rejects external tensor files. `--verify` exercises component,
suffix-query, stochastic, and integrity controls against the local native
weights; it does not establish universal parity or financial accuracy.
Checksums detect changed artifacts, not authenticity when an attacker can
replace the entire bundle and manifest.

## Exporting from the Hugging Face cache

`--tokenizer` and `--model` may point at a snapshot folder in the Hugging Face
cache, for example
`~/.cache/huggingface/hub/models--NeoQuasar--Kronos-small/snapshots/<revision>`.
The files in a snapshot folder are symlinks into the repository's `blobs`
folder. A checkpoint symlink is accepted only when its folder is inside
`<repo>/snapshots/` and the link resolves to a regular file directly inside
`<repo>/blobs/`. A link to anywhere else (outside the cache, into another
repository, through a blob that is itself a link elsewhere) or a dangling link
is refused with `Checkpoint symlink does not resolve to a regular file in its
Hugging Face cache repository blobs folder`. Files inside an exported ONNX
bundle must still be regular files; symlinks there are always refused. See
[loading-checkpoints.md](loading-checkpoints.md) for filling the cache.

## Execution providers other than CPU

For any provider other than `CPUExecutionProvider`, `load_onnx_bundle` sets
the ONNX Runtime session option `session.disable_cpu_ep_fallback=1` and
requests that provider alone. Every node of every graph must then have a
kernel on that provider, or session creation fails. There is a report that
this fails for the exported graphs on `CUDAExecutionProvider`. The
maintainers have not reproduced it: the environment used for the ONNX tests
has the CPU build of `onnxruntime` 1.23.2, whose available providers are
`AzureExecutionProvider` and `CPUExecutionProvider`, so no CUDA result is
claimed here.

The graphs use only the default `ai.onnx` domain at opset 20. Operator types
found in a bundle exported from `NeoQuasar/Kronos-small` with
`NeoQuasar/Kronos-Tokenizer-base` (torch 2.13.0, onnx 1.22.0):

| Graph | Nodes | Operator types |
| --- | --- | --- |
| `encode` | 710 | Add, Cast, Clip, Concat, Constant, Cos, Div, Einsum, Equal, Expand, Gather, Greater, GreaterOrEqual, Identity, MatMul, Mul, Neg, Pow, Range, ReduceL2, ReduceMean, ReduceSum, Reshape, Shape, Sigmoid, Sin, Slice, Softmax, Sqrt, Sub, Transpose, Trilu, Unsqueeze, Where |
| `s1` | 1736 | Add, Cast, Concat, Constant, Cos, Div, Einsum, Equal, Expand, Gather, Identity, MatMul, Mul, Neg, Range, ReduceMean, Reshape, Shape, Sigmoid, Sin, Slice, Softmax, Sqrt, Sub, Transpose, Trilu, Unsqueeze, Where |
| `s2` | 240 | Add, Cast, Concat, Constant, ConstantOfShape, Cos, Div, Einsum, Equal, Expand, Gather, IsNaN, LessOrEqual, MatMul, Mul, Neg, Range, ReduceMean, Reshape, Shape, Sin, Slice, Softmax, Sqrt, Sub, Transpose, Unsqueeze, Where |
| `decode` | 689 | Add, And, Cast, Concat, Constant, Cos, Div, Einsum, Equal, Expand, Gather, Identity, Less, MatMul, Mod, Mul, Neg, Not, Range, ReduceMean, Reshape, Shape, Sigmoid, Sin, Slice, Softmax, Sqrt, Sub, Transpose, Trilu, Unsqueeze, Where, Xor |

To see where nodes land, create a plain session with CPU fallback allowed and
verbose logging; ONNX Runtime logs a `Node placements` section once it has
assigned every node to a provider:

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.log_severity_level = 0
ort.InferenceSession("/path/to/onnx-bundle/s1.onnx", sess_options=options,
                     providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

This was run only with `providers=["CPUExecutionProvider"]`, where the log
reads `All nodes placed on [CPUExecutionProvider]`. If you can run it with
CUDA, please open an issue with the nodes listed under
`CPUExecutionProvider`.
