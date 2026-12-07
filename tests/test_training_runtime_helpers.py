import random

import numpy as np
import pytest
import torch

from finetune.utils import training_utils
from finetune_csv import finetune_tokenizer


def draw():
    return random.random(), float(np.random.random()), float(torch.rand(()))


def test_shared_seeding_preserves_pipeline_rank_policy(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    training_utils.set_seed(7, rank=2)
    qlib_rank_two = draw()
    training_utils.set_seed(9)
    assert draw() == qlib_rank_two
    finetune_tokenizer.set_seed(7, rank=2)
    csv_rank_two = draw()
    training_utils.set_seed(7)
    assert draw() == csv_rank_two
    assert csv_rank_two != qlib_rank_two


@pytest.mark.parametrize("seconds, expected", [(0, "0:00:00"), (65.9, "0:01:05"),
                                               (90061, "1 day, 1:01:01")])
def test_shared_duration_keeps_existing_format(seconds, expected):
    assert finetune_tokenizer.format_time is training_utils.format_time
    assert training_utils.format_time(seconds) == expected
