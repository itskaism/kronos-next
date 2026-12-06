"""A Qlib ``--config`` file that moves the save location also moves the paths derived from it.

``finetune/config.py`` derives ``finetuned_tokenizer_path`` and ``finetuned_predictor_path`` from
``save_path`` and the folder names when ``Config`` is built; ``qlib_cli_config`` applied the file's
overrides to a plain dict afterwards, so the tokenizer was saved under the new location and the predictor
trainer loaded the old one.  Seen in the fork pull requests randyy179/Kronos #1 and #2, the fork's copy of
upstream pull request #225 with its review comments.
"""
import json
import sys

import pytest

from finetune.config import Config
from finetune.utils.exact_resume import qlib_cli_config


def cli_config(tmp_path, monkeypatch, overrides) -> dict:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(overrides))
    monkeypatch.setattr(sys, "argv", ["train_predictor.py", "--config", str(path)])
    return qlib_cli_config(Config())


def saved_by_the_trainer(config: dict, folder: str) -> str:
    # finetune/train_tokenizer.py and train_predictor.py: save_path/<folder name>/checkpoints/best_model
    return f"{config['save_path']}/{config[folder]}/checkpoints/best_model"


def test_without_overrides_the_config_is_the_defaults(tmp_path, monkeypatch):
    config = cli_config(tmp_path, monkeypatch, {})
    defaults = dict(vars(Config()))
    assert {name: config[name] for name in defaults} == defaults
    assert config["finetuned_tokenizer_path"] == saved_by_the_trainer(config, "tokenizer_save_folder_name")


def test_without_a_config_file_the_config_is_the_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_predictor.py"])
    config = qlib_cli_config(Config())
    defaults = dict(vars(Config()))
    assert {name: config[name] for name in defaults} == defaults


@pytest.mark.parametrize("overrides", [{"save_path": "runs-elsewhere"}, {"tokenizer_save_folder_name": "tok_v2"},
                                       {"save_path": "runs-elsewhere", "tokenizer_save_folder_name": "tok_v2"}])
def test_an_overridden_save_location_reaches_the_path_the_predictor_loads(tmp_path, monkeypatch, overrides):
    config = cli_config(tmp_path, monkeypatch, overrides)
    assert config["finetuned_tokenizer_path"] == saved_by_the_trainer(config, "tokenizer_save_folder_name")


@pytest.mark.parametrize("overrides", [{"save_path": "runs-elsewhere"}, {"predictor_save_folder_name": "pred_v2"}])
def test_an_overridden_save_location_reaches_the_predictor_path_too(tmp_path, monkeypatch, overrides):
    config = cli_config(tmp_path, monkeypatch, overrides)
    assert config["finetuned_predictor_path"] == saved_by_the_trainer(config, "predictor_save_folder_name")


def test_a_path_the_file_names_itself_is_kept(tmp_path, monkeypatch):
    config = cli_config(tmp_path, monkeypatch, {"save_path": "runs-elsewhere", "finetuned_tokenizer_path": "/given/tokenizer",
                                                "finetuned_predictor_path": "/given/predictor"})
    assert config["finetuned_tokenizer_path"] == "/given/tokenizer"
    assert config["finetuned_predictor_path"] == "/given/predictor"


def test_an_override_of_something_else_leaves_the_derived_paths_alone(tmp_path, monkeypatch):
    config = cli_config(tmp_path, monkeypatch, {"batch_size": 7})
    defaults = Config()
    assert config["batch_size"] == 7
    assert config["finetuned_tokenizer_path"] == defaults.finetuned_tokenizer_path
    assert config["finetuned_predictor_path"] == defaults.finetuned_predictor_path
