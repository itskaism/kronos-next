"""A healthy multi-GPU run is not aborted while rank 0 forecasts the validation cohort.

``rank_zero_call`` (finetune_csv/forecast_validation.py) runs the work on rank 0 and keeps every other rank
inside a broadcast until it is done.  PyTorch aborts an NCCL collective that waits longer than ten minutes
unless the process group was created with another timeout.  Seen in the fork luckfu/Kronos, pull requests
#30 and #31.  ``torch.distributed`` is replaced by recorders here: no process group is created.
"""
from __future__ import annotations

import importlib
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.distributed import constants


def test_other_ranks_wait_inside_a_collective_while_rank_zero_works(monkeypatch):
    """The mechanism: on a rank that is not zero, rank_zero_call does not run the work, it enters a broadcast."""
    validation = importlib.import_module("finetune_csv.forecast_validation")
    calls = []

    def broadcast_object_list(payload, src):
        calls.append(("broadcast_object_list", src))
        payload[0] = {"result": "what rank 0 computed", "error": None}

    monkeypatch.setattr(validation, "dist", SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, get_rank=lambda: 1,
        broadcast_object_list=broadcast_object_list))
    result = validation.rank_zero_call(lambda: calls.append("the long rank-zero work"))
    assert result == "what rank 0 computed"
    assert calls == [("broadcast_object_list", 0)]  # entered at once; it ends only when rank 0 has finished


def test_the_backend_default_for_a_collective_is_ten_minutes():
    """The premise, read from the installed PyTorch."""
    assert constants.default_pg_nccl_timeout == timedelta(minutes=10)


def _recorded_init(monkeypatch, module):
    recorded = []
    monkeypatch.setattr(module.dist, "init_process_group", lambda *args, **kwargs: recorded.append(kwargs))
    monkeypatch.setattr(module.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for name, value in (("RANK", "0"), ("WORLD_SIZE", "2"), ("LOCAL_RANK", "0")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("KRONOS_DDP_TIMEOUT_MINUTES", raising=False)
    return recorded


def test_the_shared_ddp_setup_gives_collectives_more_than_the_backend_default(monkeypatch):
    utils = importlib.import_module("finetune.utils.training_utils")
    recorded = _recorded_init(monkeypatch, utils)
    utils.setup_ddp()
    assert len(recorded) == 1
    assert recorded[0].get("timeout") is not None and recorded[0]["timeout"] > constants.default_pg_nccl_timeout


def test_the_sequential_runner_gives_collectives_more_than_the_backend_default(monkeypatch):
    sequential = importlib.import_module("finetune_csv.train_sequential")
    recorded = _recorded_init(monkeypatch, sequential)
    runner = object.__new__(sequential.SequentialTrainer)
    runner.world_size, runner.rank = 2, 0
    runner._setup_distributed()
    assert len(recorded) == 1
    assert recorded[0].get("timeout") is not None and recorded[0]["timeout"] > constants.default_pg_nccl_timeout


def test_the_timeout_is_two_hours_unless_the_environment_names_minutes(monkeypatch):
    utils = importlib.import_module("finetune.utils.training_utils")
    monkeypatch.delenv("KRONOS_DDP_TIMEOUT_MINUTES", raising=False)
    assert utils.ddp_collective_timeout() == timedelta(hours=2)
    monkeypatch.setenv("KRONOS_DDP_TIMEOUT_MINUTES", "45")
    assert utils.ddp_collective_timeout() == timedelta(minutes=45)


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "soon"])
def test_a_timeout_that_is_not_a_positive_number_of_minutes_is_refused(monkeypatch, value):
    utils = importlib.import_module("finetune.utils.training_utils")
    monkeypatch.setenv("KRONOS_DDP_TIMEOUT_MINUTES", value)
    with pytest.raises(ValueError):
        utils.ddp_collective_timeout()
