"""Real local-checkpoint ONNX export/runtime tests; no downloads or training.

Run with the locked optional ONNX extra installed.
Tiny seeded checkpoint weights are real model weights, not mocked graph output.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from model.kronos import Kronos, KronosTokenizer
from model.onnx_backend import export_onnx_bundle, load_local_checkpoint, load_onnx_bundle
from scripts.export_onnx import (
    _close, component_parity, forecast_parity, integrity_negative_controls, main,
    stochastic_discrimination,
)


@pytest.fixture(scope="module")
def local_checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("onnx-local-checkpoints")
    configs = {
        "tokenizer": dict(d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=2,
                          n_dec_layers=2, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                          resid_dropout_p=0.0, s1_bits=2, s2_bits=2, beta=0.25,
                          gamma0=1.0, gamma=1.0, zeta=1.0, group_size=2),
        "model": dict(s1_bits=2, s2_bits=2, n_layers=1, d_model=16, n_heads=4,
                      ff_dim=32, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                      resid_dropout_p=0.0, token_dropout_p=0.0, learn_te=True),
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(93217)
        modules = {"tokenizer": KronosTokenizer(**configs["tokenizer"]).eval(),
                   "model": Kronos(**configs["model"]).eval()}
    for kind, module in modules.items():
        directory = root / kind
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(configs[kind]), encoding="utf-8")
        torch.save(module.state_dict(), directory / "pytorch_model.bin")
    return root / "tokenizer", root / "model"


@pytest.fixture(scope="module")
def exported_bundle(local_checkpoints, tmp_path_factory):
    target = tmp_path_factory.mktemp("onnx-export") / "bundle"
    export_onnx_bundle(*local_checkpoints, target)
    return target


@pytest.fixture(scope="module")
def runtime_pair(local_checkpoints, exported_bundle):
    tokenizer, _ = load_local_checkpoint(local_checkpoints[0], kind="tokenizer")
    model, _ = load_local_checkpoint(local_checkpoints[1], kind="model")
    onnx_tokenizer, onnx_model = load_onnx_bundle(exported_bundle, provider="CPUExecutionProvider")
    return tokenizer, model, onnx_tokenizer, onnx_model


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [1, 3, 8, 2])
def test_four_components_dynamic_batch_length_and_suffix(runtime_pair, batch, length):
    reports = component_parity(*runtime_pair, batches=(batch,), lengths=(length,))
    assert reports[0]["encode_tokens_exact"]
    assert {item["query_length"] for item in reports[0]["suffixes"]} == {1, max(1, length - 1), length}


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("samples", [1, 3])
@pytest.mark.parametrize("horizon", [2, 9])
@pytest.mark.parametrize("history", [3, 6])
def test_canonical_seeded_stochastic_forecast_parity(runtime_pair, batch, samples, horizon, history):
    reports = forecast_parity(*runtime_pair, batches=(batch,), sample_counts=(samples,),
                              horizons=(horizon,), history_lengths=(history,), max_context=4)
    assert reports[0]["sampled_token_trace_exact"]
    assert reports[0]["horizon"] == horizon
    # H=9 crosses the context boundary twice. No greedy-only shortcut is used.
    assert reports[0]["max_context"] == 4


def test_all_four_missing_and_tampered_graphs_rejected(exported_bundle):
    reports = integrity_negative_controls(exported_bundle)
    assert len(reports) == 8
    assert all(item["rejected"] for item in reports)


def test_manifest_binds_configs_lineage_weights_and_graphs(exported_bundle, local_checkpoints):
    manifest = json.loads((exported_bundle / "manifest.json").read_text())
    assert set(manifest["graphs"]) == {"encode", "s1", "s2", "decode"}
    for kind, path in zip(("tokenizer", "model"), local_checkpoints):
        module, lineage = load_local_checkpoint(path, kind=kind)
        recorded = manifest["lineage"][kind]
        assert recorded["state"] == lineage["state"]
        assert recorded["checkpoint_sha256"] == hashlib.sha256((path / "pytorch_model.bin").read_bytes()).hexdigest()
        coverage = recorded["trainable_parameter_coverage"]
        assert set(coverage) == {name for name, value in module.named_parameters() if value.requires_grad}
        for name, item in coverage.items():
            if kind == "tokenizer" and name.startswith("post_quant_embed_pre."):
                assert item == {"usage": "training_only_coarse_reconstruction", "graphs": {}}
            else:
                assert item["usage"] == "inference"
                assert item["graphs"]
                for graph, initializers in item["graphs"].items():
                    for initializer in initializers:
                        assert manifest["graphs"][graph]["parameter_bindings"][name] == initializer
                        assert manifest["graphs"][graph]["initializers"][initializer]["sha256"] == recorded["state"][name]["sha256"]


@pytest.mark.parametrize("kind", ["tokenizer", "model"])
def test_checkpoint_requires_every_trainable_weight(local_checkpoints, tmp_path, kind):
    original = local_checkpoints[0 if kind == "tokenizer" else 1]
    target = tmp_path / kind
    shutil.copytree(original, target)
    module, _ = load_local_checkpoint(original, kind=kind)
    # Even the tokenizer's inference-unused training head must be present.
    missing = "post_quant_embed_pre.weight" if kind == "tokenizer" else next(iter(dict(module.named_parameters())))
    state = torch.load(target / "pytorch_model.bin", map_location="cpu", weights_only=True)
    del state[missing]
    torch.save(state, target / "pytorch_model.bin")
    with pytest.raises(ValueError, match="Strict checkpoint coverage failed"):
        load_local_checkpoint(target, kind=kind)
    if kind == "tokenizer":
        with pytest.raises(ValueError, match="Strict checkpoint coverage failed"):
            export_onnx_bundle(target, local_checkpoints[1], tmp_path / "invalid-bundle")
        assert not (tmp_path / "invalid-bundle").exists()


@pytest.mark.parametrize("mutation", ["extra", "dtype", "shape", "nonfinite"])
def test_checkpoint_rejects_unmatched_or_invalid_state(local_checkpoints, tmp_path, mutation):
    target = tmp_path / "checkpoint"
    shutil.copytree(local_checkpoints[1], target)
    state = torch.load(target / "pytorch_model.bin", map_location="cpu", weights_only=True)
    key = "embedding.emb_s1.weight"
    if mutation == "extra":
        state["unrecognized.weight"] = torch.ones(1)
        message = "Strict checkpoint coverage failed"
    elif mutation == "dtype":
        state[key] = state[key].double()
        message = "shape/dtype mismatch"
    elif mutation == "shape":
        state[key] = state[key][:-1]
        message = "shape/dtype mismatch"
    else:
        state[key][0, 0] = float("nan")
        message = "Nonfinite checkpoint tensor"
    torch.save(state, target / "pytorch_model.bin")
    with pytest.raises(ValueError, match=message):
        load_local_checkpoint(target, kind="model")


def test_safe_safetensors_checkpoint_load_and_ambiguous_file_rejection(local_checkpoints, tmp_path):
    from safetensors.torch import save_file
    target = tmp_path / "safe"
    shutil.copytree(local_checkpoints[1], target)
    state = torch.load(target / "pytorch_model.bin", map_location="cpu", weights_only=True)
    save_file(state, str(target / "model.safetensors"))
    with pytest.raises(ValueError, match="exactly one"):
        load_local_checkpoint(target, kind="model")
    (target / "pytorch_model.bin").unlink()
    loaded, lineage = load_local_checkpoint(target, kind="model")
    assert lineage["checkpoint_file"] == "model.safetensors"
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


def test_eval_only_nn_module_and_no_implicit_precision_change(runtime_pair):
    for module in runtime_pair[2:]:
        assert isinstance(module, torch.nn.Module)
        assert module.eval().to("cpu") is module
        assert module.training is False
        assert module.supports_kv_cache is False
        assert module.backend == "onnxruntime"
        assert module.execution_provider == "CPUExecutionProvider"
        for session in module.sessions.values():
            assert session.get_providers() == ["CPUExecutionProvider"]
        with pytest.raises(RuntimeError, match="eval-only"):
            module.train()
        with pytest.raises(ValueError, match="float32"):
            module.double()
        assert module._device_anchor.dtype == torch.float32


def test_unavailable_provider_is_rejected_not_replaced(exported_bundle):
    assert "NotAnExecutionProvider" not in ort.get_available_providers()
    with pytest.raises(ValueError, match="provider is unavailable"):
        load_onnx_bundle(exported_bundle, provider="NotAnExecutionProvider")


@pytest.mark.parametrize("filename", ["tokenizer_config.json", "model_config.json", "manifest.json"])
def test_config_and_manifest_tampering_rejected(exported_bundle, tmp_path, filename):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    path = copy / filename
    value = json.loads(path.read_text())
    value["untrusted_added_field"] = True
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_onnx_bundle(copy)


def test_lineage_hash_is_checked_independently(exported_bundle, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["lineage"]["model"]["checkpoint_sha256"] = "0" * 64
    del manifest["bundle_sha256"]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    manifest["bundle_sha256"] = hashlib.sha256(canonical).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="lineage hash mismatch"):
        load_onnx_bundle(copy)


def test_symlink_graph_is_not_accepted(exported_bundle, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    (copy / "encode.onnx").unlink()
    (copy / "encode.onnx").symlink_to(exported_bundle / "encode.onnx")
    with pytest.raises(ValueError, match="Missing or non-regular"):
        load_onnx_bundle(copy)


def _hub_cache_snapshot(source, root, repo):
    """Mimic the Hugging Face cache: snapshot entries are relative links into blobs/."""
    blobs = root / repo / "blobs"
    snapshot = root / repo / "snapshots" / "0123456789abcdef"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        blob = blobs / hashlib.sha256(item.read_bytes()).hexdigest()
        shutil.copyfile(item, blob)
        (snapshot / item.name).symlink_to(Path("..", "..", "blobs", blob.name))
    return snapshot


def test_export_accepts_hub_cache_snapshot_symlinks(local_checkpoints, tmp_path, capsys):
    cache = tmp_path / "hub"
    snapshots = [_hub_cache_snapshot(source, cache, f"models--org--{source.name}")
                 for source in local_checkpoints]
    for snapshot, source, kind in zip(snapshots, local_checkpoints, ("tokenizer", "model")):
        _, cached = load_local_checkpoint(snapshot, kind=kind)
        _, plain = load_local_checkpoint(source, kind=kind)
        assert cached == plain
    output = tmp_path / "bundle"
    assert main(["--tokenizer", str(snapshots[0]), "--model", str(snapshots[1]),
                 "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["export"]["bundle_sha256"] == json.loads((output / "manifest.json").read_text())["bundle_sha256"]


@pytest.mark.parametrize("filename", ["config.json", "pytorch_model.bin"])
@pytest.mark.parametrize("escape", ["outside_cache", "other_repository", "blob_links_outside",
                                    "not_a_snapshot", "dangling"])
def test_export_refuses_symlinks_leaving_the_cache_repository(local_checkpoints, tmp_path, filename, escape):
    cache = tmp_path / "hub"
    snapshot = _hub_cache_snapshot(local_checkpoints[1], cache, "models--org--model")
    link = snapshot / filename
    blob = link.resolve()
    link.unlink()
    outside = tmp_path / "outside" / filename
    outside.parent.mkdir()
    shutil.copyfile(blob, outside)
    if escape == "outside_cache":
        link.symlink_to(outside)
    elif escape == "other_repository":
        other = _hub_cache_snapshot(local_checkpoints[1], cache, "models--org--other")
        link.symlink_to(Path("..", "..", "..", "models--org--other", "blobs", (other / filename).resolve().name))
    elif escape == "blob_links_outside":
        blob.unlink()
        blob.symlink_to(outside)
        link.symlink_to(Path("..", "..", "blobs", blob.name))
    elif escape == "not_a_snapshot":
        link.symlink_to(Path("..", "..", "blobs", blob.name))
        moved = snapshot.parent.parent / "copies" / snapshot.name
        moved.parent.mkdir()
        snapshot.rename(moved)
        snapshot = moved
    else:
        blob.unlink()
        link.symlink_to(Path("..", "..", "blobs", blob.name))
    with pytest.raises(ValueError, match="Hugging Face cache repository"):
        load_local_checkpoint(snapshot, kind="model")
    with pytest.raises(ValueError, match="Hugging Face cache repository"):
        export_onnx_bundle(local_checkpoints[0], snapshot, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_existing_bundle_is_never_overwritten(local_checkpoints, exported_bundle):
    before = (exported_bundle / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        export_onnx_bundle(*local_checkpoints, exported_bundle)
    assert (exported_bundle / "manifest.json").read_bytes() == before


def test_checkpoint_loading_preserves_caller_rng(local_checkpoints):
    before = torch.random.get_rng_state().clone()
    load_local_checkpoint(local_checkpoints[0], kind="tokenizer")
    load_local_checkpoint(local_checkpoints[1], kind="model")
    torch.testing.assert_close(torch.random.get_rng_state(), before, atol=0, rtol=0)


def test_runtime_rejects_invalid_suffix_and_split_token_contract(runtime_pair):
    tokenizer, model = runtime_pair[2:]
    with pytest.raises(ValueError, match="half=True"):
        tokenizer.encode(torch.zeros(1, 2, 6))
    with pytest.raises(ValueError, match="vocabulary"):
        tokenizer.decode((torch.full((1, 2), 4, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long)), half=True)
    with pytest.raises(ValueError, match="suffix"):
        model.decode_s2(torch.zeros(1, 2, model.d_model), torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="int64"):
        model.decode_s2(torch.zeros(1, 2, model.d_model), torch.zeros(1, 1))


def test_export_cli_uses_real_local_checkpoints(local_checkpoints, tmp_path, capsys):
    output = tmp_path / "cli-bundle"
    assert main(["--tokenizer", str(local_checkpoints[0]), "--model", str(local_checkpoints[1]),
                 "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    manifest = json.loads((output / "manifest.json").read_text())
    assert report["export"]["bundle_sha256"] == manifest["bundle_sha256"]
    assert report["export"]["runtime_parity_exercised"] is False


def _rehash_manifest(directory, manifest):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()
    manifest["lineage_sha256"] = digest(manifest["lineage"])
    manifest.pop("bundle_sha256", None)
    manifest["bundle_sha256"] = digest(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("kind", ["tokenizer", "model"])
@pytest.mark.parametrize("mutation", ["empty", "missing", "trainable", "shape", "dtype"])
def test_rehashed_lineage_must_match_independent_architecture(exported_bundle, tmp_path, monkeypatch, kind, mutation):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    record = manifest["lineage"][kind]
    name = next(name for name, value in record["state"].items() if value["trainable"])
    if mutation == "empty":
        record["state"] = {}
        record["trainable_parameter_coverage"] = {}
    elif mutation == "missing":
        del record["state"][name]
        del record["trainable_parameter_coverage"][name]
    elif mutation == "trainable":
        record["state"][name]["trainable"] = False
        del record["trainable_parameter_coverage"][name]
    elif mutation == "shape":
        record["state"][name]["shape"][0] += 1
    else:
        record["state"][name]["dtype"] = "<f8"
    _rehash_manifest(copy, manifest)

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid architecture inventory reached ONNX checker/runtime")

    monkeypatch.setattr(onnx.checker, "check_model", forbidden)
    monkeypatch.setattr(ort, "InferenceSession", forbidden)
    with pytest.raises(ValueError, match="Architecture state"):
        load_onnx_bundle(copy)


def _add_tensor_location_probe(graph, location, external):
    tensor = onnx.numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="review_tensor")
    if external:
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="must-not-be-read.bin")
    constant = onnx.helper.make_node("Constant", [], ["review_unused"], value=tensor)
    if location == "constant":
        graph.graph.node.append(constant)
    elif location == "tensor_list":
        node = onnx.helper.make_node("Constant", [], ["review_unused"])
        node.attribute.append(onnx.helper.make_attribute("values", [tensor]))
        graph.graph.node.append(node)
    elif location in {"sparse_attribute", "sparse_initializer"}:
        indices = onnx.numpy_helper.from_array(np.array([0], dtype=np.int64))
        sparse = onnx.helper.make_sparse_tensor(tensor, indices, [1])
        if location == "sparse_initializer":
            graph.graph.sparse_initializer.append(sparse)
        else:
            graph.graph.node.append(onnx.helper.make_node("Constant", [], ["review_unused"],
                                                         sparse_value=sparse))
    elif location == "function":
        graph.functions.append(onnx.helper.make_function(
            "review.local", "UnusedFunction", [], ["review_unused"], [constant],
            [onnx.helper.make_opsetid("", 20)]))
    else:
        nested = onnx.helper.make_graph(
            [constant], "review_nested", [],
            [onnx.helper.make_tensor_value_info("review_unused", onnx.TensorProto.FLOAT, [1])])
        graph.graph.node.append(onnx.helper.make_node(
            "If", ["review_condition"], ["review_nested_output"], then_branch=nested, else_branch=nested))


@pytest.mark.parametrize("graph_name", ["encode", "s2"])
@pytest.mark.parametrize("location", ["constant", "tensor_list", "sparse_attribute",
                                      "sparse_initializer", "function", "nested_graph"])
def test_external_tensors_rejected_before_checker_or_runtime(exported_bundle, tmp_path, monkeypatch, location, graph_name):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    path = copy / f"{graph_name}.onnx"
    graph = onnx.load_model_from_string(path.read_bytes())
    _add_tensor_location_probe(graph, location, external=True)
    payload = graph.SerializeToString()
    path.write_bytes(payload)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["graphs"][graph_name]["sha256"] = hashlib.sha256(payload).hexdigest()
    _rehash_manifest(copy, manifest)

    def forbidden(*args, **kwargs):
        raise AssertionError("External tensor reached checker/runtime before preflight rejection")

    monkeypatch.setattr(onnx.checker, "check_model", forbidden)
    monkeypatch.setattr(ort, "InferenceSession", forbidden)
    with pytest.raises(ValueError, match="External ONNX tensor data"):
        load_onnx_bundle(copy)


@pytest.mark.parametrize("location", ["sparse_attribute", "sparse_initializer", "function", "nested_graph"])
def test_embedded_unsupported_structures_also_fail_before_checker(exported_bundle, tmp_path, monkeypatch, location):
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    path = copy / "encode.onnx"
    graph = onnx.load_model_from_string(path.read_bytes())
    _add_tensor_location_probe(graph, location, external=False)
    payload = graph.SerializeToString()
    path.write_bytes(payload)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["graphs"]["encode"]["sha256"] = hashlib.sha256(payload).hexdigest()
    _rehash_manifest(copy, manifest)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unsupported structure reached checker/runtime")

    monkeypatch.setattr(onnx.checker, "check_model", forbidden)
    monkeypatch.setattr(ort, "InferenceSession", forbidden)
    with pytest.raises(ValueError, match="unsupported"):
        load_onnx_bundle(copy)


def test_equivalent_embedded_constant_passes_preflight(exported_bundle, tmp_path):
    from model.onnx_backend import _read_bundle
    copy = tmp_path / "bundle"
    shutil.copytree(exported_bundle, copy)
    path = copy / "encode.onnx"
    graph = onnx.load_model_from_string(path.read_bytes())
    _add_tensor_location_probe(graph, "constant", external=False)
    payload = graph.SerializeToString()
    path.write_bytes(payload)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["graphs"]["encode"]["sha256"] = hashlib.sha256(payload).hexdigest()
    _rehash_manifest(copy, manifest)
    loaded, _, _ = _read_bundle(copy)
    assert loaded["graphs"]["encode"]["sha256"] == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("boundary", ["encode", "stamp", "context"])
@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_public_float_boundaries_reject_nonfinite_before_run(runtime_pair, monkeypatch, boundary, nonfinite):
    tokenizer, model = runtime_pair[2:]

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid tensor reached ONNX session execution")

    monkeypatch.setattr(tokenizer, "_run", forbidden)
    monkeypatch.setattr(model, "_run", forbidden)
    pre = torch.zeros(1, 2, dtype=torch.int64)
    width = {"encode": 6, "stamp": 5, "context": model.d_model}[boundary]
    value = torch.zeros(1, 2, width)
    value[0, 0, 0] = nonfinite
    with pytest.raises(ValueError, match="finite"):
        if boundary == "encode":
            tokenizer.encode(value, half=True)
        elif boundary == "stamp":
            model.decode_s1(pre, pre, value)
        else:
            model.decode_s2(value, pre[:, -1:])


@pytest.mark.parametrize("boundary", ["encode", "stamp", "context"])
@pytest.mark.parametrize("non_tensor", [None, [], np.zeros((1, 2, 6), dtype=np.float32)])
def test_public_float_boundaries_reject_non_tensors(runtime_pair, monkeypatch, boundary, non_tensor):
    tokenizer, model = runtime_pair[2:]

    def forbidden(*args, **kwargs):
        raise AssertionError("Non-tensor reached ONNX session execution")

    monkeypatch.setattr(tokenizer, "_run", forbidden)
    monkeypatch.setattr(model, "_run", forbidden)
    pre = torch.zeros(1, 2, dtype=torch.int64)
    with pytest.raises(ValueError):
        if boundary == "encode":
            tokenizer.encode(non_tensor, half=True)
        elif boundary == "stamp":
            model.decode_s1(pre, pre, non_tensor)
        else:
            model.decode_s2(non_tensor, pre[:, -1:])


def test_stamp_float32_conversion_cannot_introduce_infinity(runtime_pair, monkeypatch):
    model = runtime_pair[3]

    def forbidden(*args, **kwargs):
        raise AssertionError("Overflowed timestamp reached ONNX session execution")

    monkeypatch.setattr(model, "_run", forbidden)
    pre = torch.zeros(1, 2, dtype=torch.int64)
    stamp = torch.full((1, 2, 5), 1e100, dtype=torch.float64)
    with pytest.raises(ValueError, match="remain finite"):
        model.decode_s1(pre, pre, stamp)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["both", "actual", "expected"])
def test_parity_comparator_rejects_nonfinite_even_when_matching(nonfinite, side):
    actual = np.array([nonfinite if side in {"both", "actual"} else 1.0])
    expected = np.array([nonfinite if side in {"both", "expected"} else 1.0])
    with pytest.raises(AssertionError, match="must be finite"):
        _close(actual, expected, atol=2e-5, rtol=2e-5)


def test_parity_comparator_still_discriminates_finite_errors():
    assert _close(np.array([1.0]), np.array([1.0]), atol=0, rtol=0) == 0
    with pytest.raises(AssertionError):
        _close(np.array([1.0]), np.array([2.0]), atol=2e-5, rtol=2e-5)


def test_real_multiseed_sampling_and_greedy_negative_control(runtime_pair):
    report = stochastic_discrimination(*runtime_pair)
    assert report["same_seed_repeatable"]
    assert report["different_seed_trace_variation"]
    assert report["greedy_negative_control_rejected"]
    assert len(set(report["seeds"])) == 3
    assert report["horizon"] > report["max_context"]
