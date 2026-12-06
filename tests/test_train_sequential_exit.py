"""A failed sequential run exits without waiting at a barrier the other ranks may never reach."""
import sys
from types import SimpleNamespace

import pytest

from finetune_csv import train_sequential


@pytest.mark.parametrize("success,code", [(True, 0), (False, 1)])
def test_exit_path_barrier_only_after_success(monkeypatch, success, code):
    calls = []

    class Trainer:
        def __init__(self, config_path):
            self.config = SimpleNamespace()

        def run_training(self):
            return success

    monkeypatch.setattr(train_sequential, "SequentialTrainer", Trainer)
    monkeypatch.setattr(train_sequential.dist, "is_available", lambda: True)
    monkeypatch.setattr(train_sequential.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train_sequential.dist, "barrier", lambda: calls.append("barrier"))
    monkeypatch.setattr(train_sequential.dist, "destroy_process_group", lambda: calls.append("destroy"))
    monkeypatch.setattr(sys, "argv", ["train_sequential"])
    with pytest.raises(SystemExit) as exit_info:
        train_sequential.main()
    assert exit_info.value.code == code
    assert calls == (["barrier", "destroy"] if success else ["destroy"])
