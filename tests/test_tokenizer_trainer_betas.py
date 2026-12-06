"""Both tokenizer trainers build AdamW with the configured betas, not PyTorch's default (0.9, 0.999)."""
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


class Built(Exception):
    pass


@pytest.mark.parametrize("family", ["qlib", "csv"])
def test_tokenizer_optimizer_uses_the_configured_betas(monkeypatch, tmp_path, family):
    directory, filename = ("finetune", "train_tokenizer.py") if family == "qlib" else ("finetune_csv", "finetune_tokenizer.py")
    monkeypatch.syspath_prepend(str(ROOT / directory))
    spec = importlib.util.spec_from_file_location(f"{family}_betas_fixture", ROOT / directory / filename)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    monkeypatch.setattr(trainer.dist, "is_initialized", lambda: False)
    dataset = SimpleNamespace(observed_feature_indices=list(range(6)))
    loaders = (None, None, dataset, None) + ((None, None) if family == "csv" else ())
    monkeypatch.setattr(trainer, "create_dataloaders", lambda *args: loaders)
    seen = {}

    def adamw(params, **kwargs):
        seen.update(kwargs)
        raise Built

    monkeypatch.setattr(torch.optim, "AdamW", adamw)
    config = dict(batch_size=1, accumulation_steps=1, tokenizer_learning_rate=1e-3, adam_weight_decay=0.1,
                  adam_beta1=0.8, adam_beta2=0.9, epochs=1, tokenizer_epochs=1, log_interval=1)
    model = torch.nn.Linear(1, 1)
    with pytest.raises(Built):
        if family == "qlib":
            trainer.train_model(model, torch.device("cpu"), config, str(tmp_path), None, 0, 1)
        else:
            trainer.train_tokenizer(model, torch.device("cpu"), SimpleNamespace(**config), str(tmp_path),
                                    logging.getLogger("betas-fixture"))
    assert seen["betas"] == (0.8, 0.9)
