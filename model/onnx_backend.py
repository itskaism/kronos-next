"""Optional, eval-only four-graph ONNX backend for the canonical Predictor.

Install onnx==1.19.1 and onnxruntime==1.23.2 alongside torch==2.7.1.
Export is local-only and uses safe, strict checkpoint loading. Bundle hashes
provide corruption detection and content identity, not publisher authentication.
The tokenizer's training-only coarse reconstruction head is loaded and recorded
but is intentionally absent from the full-code inference graphs. No KV-cache
trimming or provider fallback is implemented.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn


SCHEMA_VERSION = 1
OPSET_VERSION = 20
_GRAPH_IO = {
    "encode": (["values"], ["pre", "post"]),
    "s1": (["pre", "post", "stamp"], ["logits", "context"]),
    "s2": (["context", "pre"], ["logits"]),
    "decode": (["pre", "post"], ["values"]),
}
_TRAINING_ONLY = {"post_quant_embed_pre.weight", "post_quant_embed_pre.bias"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _tensor_record(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous().numpy()
    value = np.ascontiguousarray(value)
    descriptor = {"shape": list(value.shape), "dtype": value.dtype.str}
    return {**descriptor, "sha256": _sha(_canonical(descriptor) + b"\0" + value.tobytes())}


def _optional(name):
    try:
        return __import__(name)
    except ImportError as exc:
        raise ImportError("ONNX requires optional onnx==1.19.1 and onnxruntime==1.23.2") from exc


def _plain_file(root, name):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Bundle filenames must be single relative path components")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or non-regular bundle file: {name}")
    return path


def _checkpoint_file(root, name):
    """Return the regular file to read for one checkpoint entry.

    A symlink is accepted only in the Hugging Face cache layout
    (``<repo>/snapshots/<revision>/<name> -> <repo>/blobs/<blob>``) and only
    when it resolves to a regular file directly inside that repository's
    ``blobs`` folder. The resolved path is returned, so later reads cannot be
    redirected by replacing the link.
    """
    path = root / name
    if not path.is_symlink():
        return _plain_file(root, name)
    target = path.resolve()
    if (root.parent.name != "snapshots" or target.parent != root.parent.parent / "blobs"
            or not target.is_file()):
        raise ValueError(f"Checkpoint symlink does not resolve to a regular file in its "
                         f"Hugging Face cache repository blobs folder: {name}")
    return target


def _architecture_class(config, kind):
    from .kronos import Kronos, KronosTokenizer

    classes = {"tokenizer": KronosTokenizer, "model": Kronos}
    if kind not in classes:
        raise ValueError("kind must be tokenizer or model")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be an object")
    cls = classes[kind]
    parameters = inspect.signature(cls.__init__).parameters
    fields = set(parameters) - {"self"}
    required = {name for name in fields if parameters[name].default is inspect.Parameter.empty}
    if not required.issubset(config) or set(config) - fields:
        raise ValueError(f"Checkpoint config fields mismatch: missing={sorted(required - set(config))}, "
                         f"unexpected={sorted(set(config) - fields)}")
    return cls


def _validate_state_inventory(config, lineage, kind):
    """Derive required metadata from the architecture, not the supplied ledger.

    Meta construction avoids allocating another checkpoint-sized set of weights
    merely to recover names/shapes/dtypes. No checkpoint or graph code executes.
    """
    cls = _architecture_class(config, kind)
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        architecture = cls(**config)
    trainable = {name for name, value in architecture.named_parameters() if value.requires_grad}
    expected = architecture.state_dict()
    state = lineage.get("state")
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError(f"Architecture state inventory mismatch: {kind}")
    dtypes = {}
    for name, value in expected.items():
        if value.dtype not in dtypes:
            dtypes[value.dtype] = torch.empty(0, dtype=value.dtype, device="cpu").numpy().dtype.str
        record = state[name]
        if (not isinstance(record, dict) or set(record) != {"shape", "dtype", "sha256", "trainable"}
                or not isinstance(record["shape"], list) or any(type(dim) is not int for dim in record["shape"])
                or record["shape"] != list(value.shape) or record["dtype"] != dtypes[value.dtype]
                or record["trainable"] is not (name in trainable)):
            raise ValueError(f"Architecture state metadata mismatch: {kind}.{name}")
        digest = record["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid state tensor digest: {kind}.{name}")


def load_local_checkpoint(directory, *, kind):
    """Load a local HF-format config and complete state dict, never a hub ID.

    Exactly one model.safetensors or pytorch_model.bin is accepted. The latter
    is read with weights_only=True; no pickle fallback or partial loads exist.
    Returns the real PyTorch module and its content-derived lineage record.
    """
    if kind not in {"tokenizer", "model"}:
        raise ValueError("kind must be tokenizer or model")
    root = Path(directory).resolve(strict=True)
    config_bytes = _checkpoint_file(root, "config.json").read_bytes()
    config = json.loads(config_bytes)
    cls = _architecture_class(config, kind)
    names = [name for name in ("model.safetensors", "pytorch_model.bin") if os.path.lexists(root / name)]
    if len(names) != 1:
        raise ValueError("Require exactly one model.safetensors or pytorch_model.bin")
    checkpoint_name = names[0]
    checkpoint = _checkpoint_file(root, checkpoint_name)
    checkpoint_bytes_hash = _sha(checkpoint.read_bytes())
    if checkpoint_name.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(str(checkpoint), device="cpu")
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Checkpoint must be a plain tensor state dictionary")
    # Construction must not alter the caller's sampling stream.
    with torch.random.fork_rng(devices=[]):
        module = cls(**config).cpu().eval()
    expected = module.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"Strict checkpoint coverage failed: missing={sorted(set(expected) - set(state))}, "
                         f"unexpected={sorted(set(state) - set(expected))}")
    for name, value in state.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f"Checkpoint tensor shape/dtype mismatch: {name}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {name}")
    module.load_state_dict(state, strict=True)
    from kronos_ops.checkpoint_pairing import bind_local_checkpoint_pairing
    bind_local_checkpoint_pairing(module, root, kind=kind)
    # Reject checkpoint replacement during a multi-read safetensors/bin load.
    if _sha(checkpoint.read_bytes()) != checkpoint_bytes_hash:
        raise ValueError("Checkpoint changed during loading")
    trainable = {name for name, value in module.named_parameters() if value.requires_grad}
    lineage = {
        "checkpoint_file": checkpoint_name,
        "checkpoint_sha256": checkpoint_bytes_hash,
        "source_config_sha256": _sha(config_bytes),
        "config": config,
        "state": {name: {**_tensor_record(value), "trainable": name in trainable}
                  for name, value in sorted(state.items())},
    }
    module.checkpoint_identity = {"kind": kind, "sha256": checkpoint_bytes_hash,
                                  "config_sha256": _sha(_canonical(config))}
    return module, lineage


class _Encode(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, values):
        return tuple(self.core.encode(values, half=True))


class _S1(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, pre, post, stamp):
        return self.core.decode_s1(pre, post, stamp)


class _S2(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, context, pre):
        return self.core.decode_s2(context, pre)


class _Decode(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.register_buffer("pre_basis", 2 ** torch.arange(core.s1_bits, dtype=torch.int64))
        self.register_buffer("post_basis", 2 ** torch.arange(core.s2_bits, dtype=torch.int64))

    def forward(self, pre, post):
        # Exact nonnegative integer bit extraction, avoiding legacy exporter's
        # unsupported aten::__and__. All learned operations are the core's.
        pre_bits = torch.remainder(torch.div(pre.unsqueeze(-1), self.pre_basis, rounding_mode="floor"), 2)
        post_bits = torch.remainder(torch.div(post.unsqueeze(-1), self.post_basis, rounding_mode="floor"), 2)
        bits = torch.cat((pre_bits, post_bits), dim=-1).float() * 2 - 1
        bits = bits * (1.0 / self.core.codebook_dim ** 0.5)
        values = self.core.post_quant_embed(bits)
        for layer in self.core.decoder:
            values = layer(values)
        return self.core.head(values)


def _clear_rope_cache(module):
    # Tracing a warmed Python cache would freeze its positions to sample length.
    # Clear before EACH graph, including s2 which shares the predictor module.
    from .module import RotaryPositionalEmbedding
    for child in module.modules():
        if isinstance(child, RotaryPositionalEmbedding):
            child.seq_len_cached = None
            child.cos_cached = None
            child.sin_cached = None


def _assert_embedded_tensors(onnx, graph):
    """Scan every protobuf message before a checker or tensor decoder sees it."""
    stack, unsupported = [graph], set()
    graph_count = 0
    while stack:
        message = stack.pop()
        name = message.DESCRIPTOR.full_name
        if name == onnx.TensorProto.DESCRIPTOR.full_name:
            if message.data_location == onnx.TensorProto.EXTERNAL or message.external_data:
                raise ValueError("External ONNX tensor data is not permitted")
        elif name == onnx.GraphProto.DESCRIPTOR.full_name:
            graph_count += 1
        elif name in {onnx.SparseTensorProto.DESCRIPTOR.full_name,
                      onnx.FunctionProto.DESCRIPTOR.full_name,
                      onnx.TrainingInfoProto.DESCRIPTOR.full_name}:
            unsupported.add(name)
        for field, value in message.ListFields():
            if field.type == field.TYPE_MESSAGE:
                if field.is_repeated:
                    stack.extend(value)
                else:
                    stack.append(value)
    if unsupported or graph_count != 1:
        raise ValueError("Sparse tensors, local functions, training graphs and nested graphs are unsupported")


def _graph_initializers(onnx, graph):
    _assert_embedded_tensors(onnx, graph)
    tensors = list(graph.graph.initializer)
    return {tensor.name: _tensor_record(onnx.numpy_helper.to_array(tensor)) for tensor in tensors}


def _graph_parameter_bindings(graph, initializers):
    # The exporter deduplicates equal parameters (e.g. RMSNorm unit weights)
    # through Identity nodes. Resolve their NAMED aliases, never match an
    # unrelated parameter merely because its bytes happen to be equal.
    aliases = {node.output[0]: node.input[0] for node in graph.graph.node
               if node.op_type == "Identity" and len(node.input) == len(node.output) == 1}
    bindings = {}
    for name in set(initializers) | set(aliases):
        if not name.startswith("core."):
            continue
        source, visited = name, set()
        while source in aliases:
            if source in visited:
                raise ValueError("Cyclic ONNX parameter alias")
            visited.add(source)
            source = aliases[source]
        if source in initializers:
            bindings[name.removeprefix("core.")] = source
    return bindings


def _coverage(lineage, initializers, bindings, kind):
    relevant = ("encode", "decode") if kind == "tokenizer" else ("s1", "s2")
    coverage = {}
    for name, record in lineage["state"].items():
        if not record["trainable"]:
            continue
        matches = {}
        for graph in relevant:
            initializer = bindings[graph].get(name)
            if initializer is not None:
                if initializers[graph][initializer]["sha256"] != record["sha256"]:
                    raise ValueError(f"Graph parameter differs from checkpoint: {kind}.{name}")
                matches[graph] = [initializer]
        if kind == "tokenizer" and name in _TRAINING_ONLY:
            coverage[name] = {"usage": "training_only_coarse_reconstruction", "graphs": {}}
        elif not matches:
            raise ValueError(f"Trainable checkpoint parameter absent from inference graphs: {kind}.{name}")
        else:
            coverage[name] = {"usage": "inference", "graphs": matches}
    return coverage


def export_onnx_bundle(tokenizer_checkpoint, model_checkpoint, output_directory):
    """Export four real dynamic graphs from two strict local checkpoints.

    The output must not exist. Publication occurs only after ONNX structural
    checks and checkpoint/initializer coverage succeed. Runtime numerical parity
    is a separate explicit helper, never implied by successful export.
    """
    tokenizer, tokenizer_lineage = load_local_checkpoint(tokenizer_checkpoint, kind="tokenizer")
    model, model_lineage = load_local_checkpoint(model_checkpoint, kind="model")
    from kronos_ops.checkpoint_pairing import require_pair
    require_pair(model, tokenizer, model_source=model_checkpoint, tokenizer_source=tokenizer_checkpoint)
    if model.timeframes:
        raise ValueError("Timeframe-conditioned ONNX export is unsupported; use the PyTorch checkpoint")
    onnx = _optional("onnx")
    if (tokenizer.s1_bits, tokenizer.s2_bits) != (model.s1_bits, model.s2_bits):
        raise ValueError("Tokenizer/predictor vocabularies differ")
    if tokenizer.d_in != 6:
        raise ValueError("Canonical Predictor requires six OHLCVA input features")
    target = Path(output_directory).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Bundle target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        batch, length, query_length = 2, 5, 2
        values = torch.linspace(-1, 1, batch * length * tokenizer.d_in).reshape(batch, length, tokenizer.d_in)
        pre = torch.arange(batch * length, dtype=torch.long).reshape(batch, length) % (2 ** model.s1_bits)
        post = torch.arange(batch * length, dtype=torch.long).reshape(batch, length) % (2 ** model.s2_bits)
        stamp = torch.zeros(batch, length, 5, dtype=torch.float32)
        stamp[..., 3:] = 1
        context = torch.linspace(-1, 1, batch * length * model.d_model).reshape(batch, length, model.d_model)
        specs = {
            "encode": (_Encode(tokenizer), (values,)),
            "s1": (_S1(model), (pre, post, stamp)),
            "s2": (_S2(model), (context, pre[:, -query_length:])),
            "decode": (_Decode(tokenizer), (pre, post)),
        }
        graphs, initializers, bindings = {}, {}, {}
        for name, (wrapper, args) in specs.items():
            _clear_rope_cache(wrapper)
            wrapper.eval()
            inputs, outputs = _GRAPH_IO[name]
            axes = {key: {0: "batch", 1: "length"} for key in inputs + outputs}
            if name == "s2":
                axes["context"][1] = "context_length"
                axes["pre"][1] = axes["logits"][1] = "query_length"
            path = temporary / f"{name}.onnx"
            with torch.no_grad():
                torch.onnx.export(wrapper, args, str(path), export_params=True,
                                  opset_version=OPSET_VERSION, do_constant_folding=False,
                                  input_names=inputs, output_names=outputs, dynamic_axes=axes,
                                  dynamo=False, external_data=False)
            graph = onnx.load(str(path), load_external_data=False)
            initializers[name] = _graph_initializers(onnx, graph)
            onnx.checker.check_model(graph, full_check=True)
            bindings[name] = _graph_parameter_bindings(graph, initializers[name])
            graphs[name] = {"file": path.name, "sha256": _sha(path.read_bytes()),
                            "inputs": inputs, "outputs": outputs, "initializers": initializers[name],
                            "parameter_bindings": bindings[name]}
        lineage = {"tokenizer": tokenizer_lineage, "model": model_lineage}
        configs = {}
        for kind, record in lineage.items():
            record["trainable_parameter_coverage"] = _coverage(record, initializers, bindings, kind)
            payload = _canonical(record["config"])
            filename = f"{kind}_config.json"
            (temporary / filename).write_bytes(payload)
            configs[kind] = {"file": filename, "sha256": _sha(payload)}
        manifest = {
            "schema_version": SCHEMA_VERSION, "opset": OPSET_VERSION,
            "backend": "onnxruntime", "supports_kv_cache": False,
            "precision": "float32", "graphs": graphs, "configs": configs,
            "lineage": lineage, "lineage_sha256": _sha(_canonical(lineage)),
            "oracle_source_sha256": {name: _sha(Path(__file__).with_name(name).read_bytes())
                                     for name in ("kronos.py", "module.py")},
            "export_versions": {"torch": torch.__version__, "onnx": onnx.__version__},
        }
        manifest["bundle_sha256"] = _sha(_canonical(manifest))
        (temporary / "manifest.json").write_bytes(_canonical(manifest))
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Bundle target appeared during export: {target}")
        os.replace(temporary, target)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _read_bundle(directory):
    onnx = _optional("onnx")
    root = Path(directory).resolve(strict=True)
    manifest = json.loads(_plain_file(root, "manifest.json").read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("ONNX manifest must be an object")
    expected_hash = manifest.get("bundle_sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "bundle_sha256"}
    if expected_hash != _sha(_canonical(unsigned)):
        raise ValueError("ONNX manifest content hash mismatch")
    if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("opset") != OPSET_VERSION
            or manifest.get("precision") != "float32" or manifest.get("supports_kv_cache") is not False
            or manifest.get("backend") != "onnxruntime"):
        raise ValueError("Unsupported ONNX bundle contract")
    if set(manifest.get("graphs", {})) != set(_GRAPH_IO) or set(manifest.get("configs", {})) != {"tokenizer", "model"}:
        raise ValueError("Bundle must contain exactly four graphs and two configs")
    lineage = manifest.get("lineage")
    if not isinstance(lineage, dict) or set(lineage) != {"tokenizer", "model"} or manifest.get("lineage_sha256") != _sha(_canonical(lineage)):
        raise ValueError("Checkpoint lineage hash mismatch")
    configs = {}
    for kind in ("tokenizer", "model"):
        record = manifest["configs"][kind]
        if record["file"] != f"{kind}_config.json":
            raise ValueError("Unexpected config filename")
        payload = _plain_file(root, record["file"]).read_bytes()
        if _sha(payload) != record["sha256"]:
            raise ValueError(f"Config hash mismatch: {kind}")
        configs[kind] = json.loads(payload)
        if configs[kind] != lineage[kind]["config"]:
            raise ValueError(f"Config differs from checkpoint lineage: {kind}")
        if kind == "model" and configs[kind].get("timeframes"):
            raise ValueError("Timeframe-conditioned ONNX bundles are unsupported; use PyTorch")
        _validate_state_inventory(configs[kind], lineage[kind], kind)
    if any(configs["tokenizer"][key] != configs["model"][key] for key in ("s1_bits", "s2_bits")):
        raise ValueError("Tokenizer/predictor vocabularies differ")
    graph_bytes, initializers, bindings = {}, {}, {}
    checked_graphs = []
    for name, (inputs, outputs) in _GRAPH_IO.items():
        record = manifest["graphs"][name]
        if record["file"] != f"{name}.onnx" or record["inputs"] != inputs or record["outputs"] != outputs:
            raise ValueError(f"Graph interface mismatch: {name}")
        payload = _plain_file(root, record["file"]).read_bytes()
        if _sha(payload) != record["sha256"]:
            raise ValueError(f"Graph hash mismatch: {name}")
        graph = onnx.load_model_from_string(payload)
        actual_initializers = _graph_initializers(onnx, graph)
        if actual_initializers != record["initializers"]:
            raise ValueError(f"Graph initializer lineage mismatch: {name}")
        bindings[name] = _graph_parameter_bindings(graph, actual_initializers)
        if bindings[name] != record["parameter_bindings"]:
            raise ValueError(f"Graph parameter binding mismatch: {name}")
        if [value.name for value in graph.graph.input] != inputs or [value.name for value in graph.graph.output] != outputs:
            raise ValueError(f"Graph declared interface mismatch: {name}")
        if not any(item.domain in ("", "ai.onnx") and item.version == OPSET_VERSION for item in graph.opset_import):
            raise ValueError(f"Graph opset mismatch: {name}")
        for value in list(graph.graph.input) + list(graph.graph.output):
            dimensions = value.type.tensor_type.shape.dim
            if len(dimensions) < 2 or not dimensions[0].dim_param or not dimensions[1].dim_param:
                raise ValueError(f"Graph batch/sequence axes must be dynamic: {name}.{value.name}")
        checked_graphs.append(graph)
        graph_bytes[name], initializers[name] = payload, actual_initializers
    for kind, record in lineage.items():
        if record["trainable_parameter_coverage"] != _coverage(record, initializers, bindings, kind):
            raise ValueError(f"Trainable parameter coverage mismatch: {kind}")
    # No checker/runtime sees a bundle until every graph's tensor locations
    # and every independently derived parameter inventory have passed preflight.
    for graph in checked_graphs:
        onnx.checker.check_model(graph, full_check=True)
    return manifest, configs, graph_bytes


class _EvalAdapter(nn.Module):
    supports_kv_cache = False
    backend = "onnxruntime"

    def __init__(self, sessions, manifest, config, provider, kind):
        super().__init__()
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.sessions = sessions
        self.execution_provider = provider
        self.checkpoint_identity = {
            "kind": kind, "sha256": manifest["lineage"][kind]["checkpoint_sha256"],
            "config_sha256": manifest["configs"][kind]["sha256"],
            "onnx_bundle_sha256": manifest["bundle_sha256"],
            "lineage_sha256": manifest["lineage_sha256"],
        }
        self.config = config
        self.s1_bits, self.s2_bits = config["s1_bits"], config["s2_bits"]
        self.d_model = config["d_model"]
        self.training = False

    def train(self, mode=True):
        if mode:
            raise RuntimeError("ONNX adapters are eval-only; training requires the CUDA PyTorch model")
        return super().train(False)

    def _apply(self, fn, recurse=True):
        anchor = fn(self._device_anchor)
        if anchor.dtype != torch.float32:
            raise ValueError("ONNX bundle precision is fixed at float32")
        if self.execution_provider == "CPUExecutionProvider" and anchor.device.type != "cpu":
            raise ValueError("CPUExecutionProvider adapter must remain on CPU")
        return super()._apply(fn, recurse=recurse)

    def _run(self, graph, inputs):
        if self.training:
            raise RuntimeError("ONNX adapters cannot run in training mode")
        device = next(iter(inputs.values())).device
        if any(value.device != device for value in inputs.values()):
            raise ValueError("ONNX graph inputs must share a device")
        feed = {name: value.detach().cpu().contiguous().numpy() for name, value in inputs.items()}
        result = self.sessions[graph].run(_GRAPH_IO[graph][1], feed)
        # Session fallback is disabled, and unexpected provider drift is fatal.
        if self.sessions[graph].get_providers() != [self.execution_provider]:
            raise RuntimeError("ONNX Runtime changed the explicitly requested execution provider")
        return tuple(torch.from_numpy(value).to(device) for value in result)

    @staticmethod
    def _tokens(pre, post=None):
        if not isinstance(pre, torch.Tensor) or pre.dtype != torch.int64 or pre.ndim != 2 or min(pre.shape) < 1:
            raise ValueError("Token IDs must be nonempty int64 [batch, length] tensors")
        if post is not None:
            _EvalAdapter._tokens(post)
            if pre.shape != post.shape:
                raise ValueError("Pre/post token shapes must match")

    def _check_ids(self, value, bits):
        self._tokens(value)
        if torch.any(value < 0) or torch.any(value >= 2 ** bits):
            raise ValueError("Token ID outside checkpoint vocabulary")


class OnnxTokenizer(_EvalAdapter):
    """Canonical split-token encode/decode, backed only by validated graphs."""
    def __init__(self, sessions, manifest, config, provider):
        super().__init__(sessions, manifest, config, provider, "tokenizer")
        self.d_in = config["d_in"]
        self.codebook_dim = self.s1_bits + self.s2_bits

    def encode(self, values, half=False):
        if not half:
            raise ValueError("ONNX tokenizer supports the canonical half=True split-token interface only")
        if (not isinstance(values, torch.Tensor) or values.dtype != torch.float32 or values.ndim != 3
                or values.shape[-1] != self.d_in or min(values.shape[:2]) < 1):
            raise ValueError("Tokenizer values must be nonempty float32 [batch, length, d_in]")
        if not torch.isfinite(values).all():
            raise ValueError("Tokenizer values must be finite")
        return self._run("encode", {"values": values})

    def decode(self, tokens, half=False):
        if not half or not isinstance(tokens, (tuple, list)) or len(tokens) != 2:
            raise ValueError("ONNX decode requires [pre, post] and half=True")
        pre, post = tokens
        self._tokens(pre, post)
        self._check_ids(pre, self.s1_bits)
        self._check_ids(post, self.s2_bits)
        return self._run("decode", {"pre": pre, "post": post})[0]


class OnnxKronos(_EvalAdapter):
    """Full s1 logits/context and dynamically suffix-aligned s2 logits."""
    def __init__(self, sessions, manifest, config, provider):
        super().__init__(sessions, manifest, config, provider, "model")
        self.s1_vocab_size = 2 ** self.s1_bits

    def decode_s1(self, pre, post, stamp=None, padding_mask=None, *, output_hidden_states=False):
        if not isinstance(output_hidden_states, bool):
            raise ValueError("output_hidden_states must be boolean")
        if output_hidden_states:
            raise NotImplementedError("ONNX decode_s1 does not expose per-layer hidden states; use the PyTorch backend.")
        self._tokens(pre, post)
        self._check_ids(pre, self.s1_bits)
        self._check_ids(post, self.s2_bits)
        if padding_mask is not None:
            raise ValueError("Canonical ONNX inference does not support padding masks")
        if (not isinstance(stamp, torch.Tensor) or stamp.is_complex()
                or stamp.shape != (*pre.shape, 5)):
            raise ValueError("ONNX s1 requires real tensor timestamps shaped [batch, length, 5]")
        if not torch.isfinite(stamp).all():
            raise ValueError("ONNX s1 timestamps must be finite")
        stamp = stamp.to(torch.float32)
        if not torch.isfinite(stamp).all():
            raise ValueError("ONNX s1 timestamps must remain finite in float32")
        return self._run("s1", {"pre": pre, "post": post, "stamp": stamp})

    def decode_s2(self, context, pre, padding_mask=None):
        self._check_ids(pre, self.s1_bits)
        if padding_mask is not None:
            raise ValueError("Canonical ONNX inference does not support padding masks")
        if (not isinstance(context, torch.Tensor) or context.dtype != torch.float32 or context.ndim != 3
                or context.shape[0] != pre.shape[0] or context.shape[-1] != self.d_model
                or context.shape[1] < pre.shape[1]):
            raise ValueError("s2 needs float32 context and a nonempty query suffix no longer than context")
        if not torch.isfinite(context).all():
            raise ValueError("s2 context must be finite")
        return self._run("s2", {"context": context, "pre": pre})[0]


def load_onnx_bundle(path, *, provider="CPUExecutionProvider"):
    """Return (tokenizer, model) for KronosPredictor; never choose a provider.

    CPU inference is explicitly supported on Linux. The requested provider must
    be available and used alone. ORT's implicit CPU and retry fallback paths are
    disabled; unsupported graph/provider combinations fail instead of migrating.
    """
    ort = _optional("onnxruntime")
    if not isinstance(provider, str) or provider not in ort.get_available_providers():
        raise ValueError(f"Requested ONNX provider is unavailable: {provider!r}; available={ort.get_available_providers()}")
    manifest, configs, graphs = _read_bundle(path)
    sessions = {}
    for name, payload in graphs.items():
        options = ort.SessionOptions()
        if provider != "CPUExecutionProvider":
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(payload, sess_options=options, providers=[provider])
        session.disable_fallback()
        if session.get_providers() != [provider]:
            raise RuntimeError(f"ONNX Runtime did not honor sole provider {provider!r}: {session.get_providers()}")
        sessions[name] = session
    return (OnnxTokenizer({key: sessions[key] for key in ("encode", "decode")}, manifest, configs["tokenizer"], provider),
            OnnxKronos({key: sessions[key] for key in ("s1", "s2")}, manifest, configs["model"], provider))
