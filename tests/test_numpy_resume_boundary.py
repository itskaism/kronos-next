"""The NumPy-2 preprocessing runtime cannot silently resume a NumPy-1 run."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from finetune.utils.exact_resume import ExactResume, file_digest


def recovery(tmp_path, *, resume=None):
    source = tmp_path / "input.txt"
    source.write_text("fixed input")

    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = "fixed-windows"

        def __len__(self):
            return 4

    torch.manual_seed(0)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=4)
    return ExactResume(model, optimizer, scheduler, {"resume_from": str(resume) if resume else None},
                       [Dataset()], tmp_path / "run", steps_per_epoch=4)


def test_legacy_resume_identity_is_retained_and_numpy_two_is_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(np, "__version__", "1.26.4")
    legacy = recovery(tmp_path)
    assert "numpy" not in legacy.identity["runtime"]
    assert "pandas" not in legacy.identity["runtime"]
    monkeypatch.setattr(np, "__version__", "2.3.5")
    modern = recovery(tmp_path)
    assert modern.identity["runtime"]["numpy"] == "2.3.5"
    assert modern.identity["runtime"]["pandas"] == pd.__version__
    assert modern.identity_hash != legacy.identity_hash
    modern.save()
    checkpoint = next(Path(modern.root).glob("step-*"))
    monkeypatch.setattr(np, "__version__", "1.26.4")
    with pytest.raises(ValueError, match="identity mismatch"):
        recovery(tmp_path, resume=checkpoint)
