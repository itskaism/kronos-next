"""A predictor and a tokenizer that do not belong together are refused (kronos_ops/checkpoint_pairing.py).

No download and no released weights: tiny random models for the token widths, names for the released pairs.
"""
import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from finetune_csv.config_loader import CustomFinetuneConfig
from kronos_ops.checkpoint_pairing import PUBLISHED_PAIRS, published_name, published_pair_problem, require_pair
from model import Kronos, KronosPredictor, KronosTokenizer
from tests.test_core_numerics import tiny_pair

ROOT = Path(__file__).resolve().parents[1]
CACHE = "/cache/huggingface/hub/models--NeoQuasar--{}/snapshots/0123abcd"
CALLERS = ("webui/app.py", "examples/local_inputs.py", "finetune/qlib_test.py", "finetune/train_predictor.py",
           "finetune_csv/finetune_base_model.py", "finetune_csv/train_sequential.py")


@pytest.mark.parametrize("source,name", [
    ("NeoQuasar/Kronos-small", "Kronos-small"),
    ("NeoQuasar/Kronos-Tokenizer-2k", "Kronos-Tokenizer-2k"),
    (CACHE.format("Kronos-base"), "Kronos-base"),
    (Path(CACHE.format("Kronos-Tokenizer-base")), "Kronos-Tokenizer-base"),
    ("C:\\cache\\models--NeoQuasar--Kronos-mini\\snapshots\\ab", "Kronos-mini"),
    ("/runs/xauusd/tokenizer/best_model", None),
    ("someone-else/Kronos-small", None),
    ("/data/NeoQuasarish/Kronos-small", None),
    (None, None),
])
def test_a_source_names_a_released_repository_or_nothing(source, name):
    assert published_name(source) == name


@pytest.mark.parametrize("model,tokenizer", sorted(PUBLISHED_PAIRS.items()))
def test_the_three_released_pairs_are_accepted(model, tokenizer):
    assert published_pair_problem(f"NeoQuasar/{model}", f"NeoQuasar/{tokenizer}") is None
    assert published_pair_problem(CACHE.format(model), CACHE.format(tokenizer)) is None


@pytest.mark.parametrize("model,tokenizer,expected", [
    ("Kronos-small", "Kronos-Tokenizer-2k", "Kronos-Tokenizer-base"),  # the measured case
    ("Kronos-base", "Kronos-Tokenizer-2k", "Kronos-Tokenizer-base"),
    ("Kronos-mini", "Kronos-Tokenizer-base", "Kronos-Tokenizer-2k"),
])
def test_a_released_predictor_with_the_other_released_tokenizer_is_named(model, tokenizer, expected):
    problem = published_pair_problem(f"NeoQuasar/{model}", CACHE.format(tokenizer))
    assert problem.startswith(f"{model} was released with {expected}, not with {tokenizer}")


@pytest.mark.parametrize("model,tokenizer", [
    ("NeoQuasar/Kronos-small", "/runs/xauusd/tokenizer/best_model"),  # a fine-tuned tokenizer is not judged
    ("/runs/xauusd/basemodel/best_model", "NeoQuasar/Kronos-Tokenizer-2k"),
    ("/runs/a", "/runs/b"),
    (None, None),
])
def test_sources_that_are_not_both_released_names_are_not_judged(model, tokenizer):
    assert published_pair_problem(model, tokenizer) is None


def test_models_with_equal_token_widths_pass_and_wrong_names_still_fail():
    model, tokenizer = tiny_pair()
    require_pair(model, tokenizer)
    require_pair(model, tokenizer, model_source="NeoQuasar/Kronos-small", tokenizer_source="NeoQuasar/Kronos-Tokenizer-base")
    with pytest.raises(ValueError, match="Kronos-small was released with Kronos-Tokenizer-base"):
        require_pair(model, tokenizer, model_source="NeoQuasar/Kronos-small",
                     tokenizer_source="NeoQuasar/Kronos-Tokenizer-2k")


@pytest.mark.parametrize("changed_width", ["s1_bits", "s2_bits"])
def test_predictor_checks_pair_before_device_transfer(monkeypatch, changed_width):
    model, tokenizer = tiny_pair()
    setattr(tokenizer, changed_width, 3)
    monkeypatch.setattr(model, "to", lambda *args: pytest.fail("must refuse before a device move"))
    monkeypatch.setattr(tokenizer, "to", lambda *args: pytest.fail("must refuse before a device move"))
    with pytest.raises(ValueError, match="different token widths"):
        KronosPredictor(model, tokenizer, device="cpu")


@pytest.mark.parametrize("s1,s2", [(3, 2), (2, 3)])
def test_different_token_widths_are_refused_whatever_the_names(s1, s2):
    model, _ = tiny_pair()
    other = KronosTokenizer(d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=2, n_dec_layers=2,
                            ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, s1_bits=s1, s2_bits=s2,
                            beta=0.25, gamma0=1.0, gamma=1.0, zeta=1.0, group_size=1)
    assert isinstance(model, Kronos)
    with pytest.raises(ValueError, match=f"s1_bits 2 against {s1}, s2_bits 2 against {s2}"):
        require_pair(model, other, model_source="/runs/a", tokenizer_source="/runs/b")


def test_the_web_ui_registry_holds_released_pairs_only():
    registry = importlib.import_module("webui.app").AVAILABLE_MODELS
    assert registry, "the registry is empty"
    for entry in registry.values():
        assert PUBLISHED_PAIRS[published_name(entry["model_id"])] == published_name(entry["tokenizer_id"])


@pytest.mark.parametrize("path", CALLERS)
def test_every_place_that_loads_a_predictor_with_a_tokenizer_checks_the_pair(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "require_pair"]
    assert calls, f"{path} loads a predictor and a tokenizer without require_pair"
    for call in calls:
        assert {keyword.arg for keyword in call.keywords} == {"model_source", "tokenizer_source"}


def config(tmp_path, tokenizer, predictor):
    lines = ["data:", "  data_path: prices.csv", "model_paths:", "  exp_name: demo",
             f"  base_path: {str(tmp_path / 'out')!r}", "  base_save_path: ''", "  finetuned_tokenizer: ''",
             f"  pretrained_tokenizer: {tokenizer!r}", f"  pretrained_predictor: {predictor!r}",
             "experiment: {}", "training: {}", "device: {}"]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return CustomFinetuneConfig(str(path))


def test_a_fine_tune_configuration_naming_a_wrong_released_pair_is_refused_before_any_training(tmp_path):
    with pytest.raises(ValueError, match="Kronos-small was released with Kronos-Tokenizer-base, not with Kronos-Tokenizer-2k"):
        config(tmp_path, "NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-small")


@pytest.mark.parametrize("tokenizer,predictor", [
    ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small"),
    ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini"),
    ("/local/tokenizer", "/local/predictor"),
])
def test_a_fine_tune_configuration_with_a_released_pair_or_local_paths_loads(tmp_path, tokenizer, predictor):
    loaded = config(tmp_path, tokenizer, predictor)
    assert (loaded.pretrained_tokenizer_path, loaded.pretrained_predictor_path) == (tokenizer, predictor)


def test_the_check_needs_only_the_two_token_widths():
    require_pair(SimpleNamespace(s1_bits=10, s2_bits=10), SimpleNamespace(s1_bits=10, s2_bits=10))
    with pytest.raises(AttributeError):
        require_pair(SimpleNamespace(s1_bits=10), SimpleNamespace(s1_bits=10, s2_bits=10))
