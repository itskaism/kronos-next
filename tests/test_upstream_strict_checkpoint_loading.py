"""A checkpoint that does not fit the model class must fail to load.

``from_pretrained`` loads non-strictly unless told otherwise (huggingface_hub's ``_from_pretrained``:
``strict: bool = False``).  A class with one block more than the checkpoint holds, or a checkpoint that
misses a tensor, then loads without an error and the unmatched weights stay at random initialisation.
The replication package yilin-zhong/FRL (c03ea6f) ran its Kronos numbers through a tokenizer loaded
that way.  Every call site in the training scripts, examples and web UI passes ``strict=True``.
"""
import ast
import importlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from model import Kronos, KronosTokenizer
from tests.test_core_numerics import tiny_pair

ROOT = Path(__file__).resolve().parents[1]
CALL_SITES = (
    "webui/app.py", "examples/local_inputs.py", "finetune/qlib_test.py", "finetune/train_predictor.py",
    "finetune/train_tokenizer.py", "finetune_csv/finetune_base_model.py", "finetune_csv/finetune_tokenizer.py",
    "finetune_csv/train_sequential.py", "kronos_ops/research_training.py",
)
PINNED_PARAMETERS = {
    "NeoQuasar/Kronos-Tokenizer-base": 3_958_042,
    "NeoQuasar/Kronos-small": 24_741_376,
    "NeoQuasar/Kronos-base": 102_310_592,
}


def saved(tmp_path, kind):
    model, tokenizer = tiny_pair()
    module = model if kind == "model" else tokenizer
    module.save_pretrained(tmp_path / kind)
    return module, tmp_path / kind, type(module)


@pytest.mark.parametrize("kind", ["model", "tokenizer"])
def test_an_intact_checkpoint_loads_strictly_with_equal_weights(tmp_path, kind):
    module, directory, cls = saved(tmp_path, kind)
    loaded = cls.from_pretrained(str(directory), strict=True, local_files_only=True)
    for name, value in module.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name])


@pytest.mark.parametrize("kind", ["model", "tokenizer"])
def test_a_checkpoint_missing_a_tensor_loads_silently_by_default_and_fails_strictly(tmp_path, kind):
    module, directory, cls = saved(tmp_path, kind)
    weights = directory / "model.safetensors"
    state = load_file(weights)
    dropped = next(name for name in sorted(state) if state[name].is_floating_point() and state[name].numel() > 1)
    state.pop(dropped)
    save_file(state, weights)

    silent = cls.from_pretrained(str(directory), local_files_only=True)  # the hazard: no error at all
    assert dropped in silent.state_dict()
    with pytest.raises(RuntimeError, match="Missing key"):
        cls.from_pretrained(str(directory), strict=True, local_files_only=True)


@pytest.mark.parametrize("kind", ["model", "tokenizer"])
def test_a_checkpoint_with_a_tensor_the_class_does_not_have_fails_strictly(tmp_path, kind):
    _, directory, cls = saved(tmp_path, kind)
    weights = directory / "model.safetensors"
    state = load_file(weights)
    state["block_the_class_does_not_have.weight"] = torch.zeros(2)
    save_file(state, weights)

    cls.from_pretrained(str(directory), local_files_only=True)  # accepted by default
    with pytest.raises(RuntimeError, match="Unexpected key"):
        cls.from_pretrained(str(directory), strict=True, local_files_only=True)


@pytest.mark.parametrize("path", CALL_SITES)
def test_every_load_in_the_scripts_examples_and_web_ui_is_strict(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained"]
    assert calls, f"{path} no longer loads a checkpoint: remove it from CALL_SITES"
    for call in calls:
        strict = [keyword.value for keyword in call.keywords if keyword.arg == "strict"]
        assert len(strict) == 1 and isinstance(strict[0], ast.Constant) and strict[0].value is True, (
            f"{path}:{call.lineno} loads a checkpoint without strict=True")


@pytest.mark.checkpoint
@pytest.mark.parametrize("repo_id", sorted(PINNED_PARAMETERS))
def test_the_pinned_official_checkpoints_load_strictly(repo_id):
    """The official weights fit our classes exactly, at the revisions the web UI pins."""
    revision = importlib.import_module("webui.app").PINNED_HUB_REVISIONS.get(repo_id)
    cls = KronosTokenizer if "Tokenizer" in repo_id else Kronos
    try:
        module = cls.from_pretrained(repo_id, revision=revision, strict=True, local_files_only=True)
    except (OSError, ValueError) as error:
        if "strict" in str(error).lower() or "key" in str(error).lower():
            raise
        pytest.skip(f"{repo_id} at {revision or 'the default branch'} is not in the local cache: {type(error).__name__}")
    assert sum(parameter.numel() for parameter in module.parameters()) == PINNED_PARAMETERS[repo_id]
