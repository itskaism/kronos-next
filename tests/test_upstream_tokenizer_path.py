"""Automatic fine-tuned tokenizer path of the CSV trainer (upstream pull request #413).

The tokenizer stage saves its best model under base_save_path/tokenizer_save_name/best_model.
The predictor stage must look in the same place when `finetuned_tokenizer` is left empty.
"""
import os

import pytest

from finetune_csv.config_loader import CustomFinetuneConfig


def load(tmp_path, model_paths: dict):
    lines = ["data:", "  data_path: prices.csv", "model_paths:"]
    lines += [f"  {key}: {'null' if value is None else repr(str(value))}" for key, value in model_paths.items()]
    lines += ["experiment: {}", "training: {}", "device: {}"]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return CustomFinetuneConfig(str(path))


def base(tmp_path, **changes):
    return {"exp_name": "demo", "base_path": str(tmp_path / "out"), "base_save_path": "", "finetuned_tokenizer": "", **changes}


@pytest.mark.parametrize("empty", ["", None])
def test_default_names_keep_the_previous_automatic_path(tmp_path, empty):
    config = load(tmp_path, base(tmp_path, finetuned_tokenizer=empty))
    assert config.finetuned_tokenizer_path == f"{tmp_path}/out/demo/tokenizer/best_model"
    assert config.finetuned_tokenizer_path == config.tokenizer_best_model_path


@pytest.mark.parametrize("changes", [
    {"tokenizer_save_name": "tok_v2"},
    {"base_save_path": "{root}/elsewhere"},
    {"base_save_path": "{root}/runs/{{exp_name}}-b", "tokenizer_save_name": "tok_v2"},
])
def test_automatic_path_follows_the_configured_save_location(tmp_path, changes):
    changes = {key: value.format(root=tmp_path) for key, value in changes.items()}
    config = load(tmp_path, base(tmp_path, **changes))
    assert config.finetuned_tokenizer_path == config.tokenizer_best_model_path
    assert "{exp_name}" not in config.finetuned_tokenizer_path


def test_predictor_stage_finds_the_checkpoint_the_tokenizer_stage_wrote(tmp_path):
    config = load(tmp_path, base(tmp_path, tokenizer_save_name="tok_v2"))
    os.makedirs(config.tokenizer_best_model_path)  # what the tokenizer stage creates
    other_run = tmp_path / "out" / "demo" / "tokenizer" / "best_model"
    other_run.mkdir(parents=True)                  # an older run under the default name
    assert os.path.isdir(config.finetuned_tokenizer_path)
    assert os.path.realpath(config.finetuned_tokenizer_path) != os.path.realpath(other_run)


def test_explicit_and_templated_tokenizer_paths_are_kept(tmp_path):
    explicit = load(tmp_path, base(tmp_path, finetuned_tokenizer=str(tmp_path / "given"), tokenizer_save_name="tok_v2"))
    assert explicit.finetuned_tokenizer_path == str(tmp_path / "given")
    templated = load(tmp_path, base(tmp_path, finetuned_tokenizer=str(tmp_path / "{exp_name}" / "tok")))
    assert templated.finetuned_tokenizer_path == str(tmp_path / "demo" / "tok")


def test_a_config_without_the_key_is_left_alone(tmp_path):
    paths = base(tmp_path)
    del paths["finetuned_tokenizer"]
    assert load(tmp_path, paths).finetuned_tokenizer_path is None
