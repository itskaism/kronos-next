"""The Qlib tokenizer trainer logs the batch one optimizer step really sees.

The trainer splits each loaded batch into ``accumulation_steps`` micro-batches and steps once per loaded
batch (finetune/train_tokenizer.py, the gradient accumulation loop), so a step sees batch_size samples per
rank.  The log line multiplied by ``accumulation_steps`` as well; the line is upstream's (67b630e).
"""
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


class Stop(Exception):
    """Raised by the stubbed loader factory: the log line is printed before any data is touched."""


def logged(monkeypatch, capsys, config, world_size):
    monkeypatch.syspath_prepend(str(ROOT / "finetune"))
    spec = importlib.util.spec_from_file_location("upstream_qlib_tokenizer_trainer_log", ROOT / "finetune" / "train_tokenizer.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(trainer, "create_dataloaders", stop)
    with pytest.raises(Stop):
        trainer.train_model(None, torch.device("cpu"), config, "", None, 0, world_size)
    return capsys.readouterr().out


def test_the_logged_effective_batch_is_what_one_optimizer_step_sees(monkeypatch, capsys):
    out = logged(monkeypatch, capsys, {"batch_size": 8, "accumulation_steps": 4}, world_size=2)
    assert "BATCHSIZE (per GPU): 8" in out
    assert "Effective total batch size: 16" in out  # 8 per rank on 2 ranks; not 64


def test_without_accumulation_the_line_is_unchanged(monkeypatch, capsys):
    out = logged(monkeypatch, capsys, {"batch_size": 8, "accumulation_steps": 1}, world_size=3)
    assert "Effective total batch size: 24" in out
