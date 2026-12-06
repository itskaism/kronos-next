"""The rotary table cache hands every caller the table of its own length.

``_update_cos_sin_cache`` wrote the cache key before the tables and returned the attributes.  A second
caller with another sequence length arriving in between (a second thread on one model) left a key that
named one length next to tables of another, and the next caller was handed a table of the wrong length.
Reported for upstream's code by the fork mybasket-jack/Kronos at dd834d6 and, independently, by
kisalayk-source/StockPulse at 8c053f6; the first of those patches stores the tables as persistent
buffers, which changes the state-dict keys.  The interleaving is produced here without threads: in the middle of one
table build a second, complete build for another length runs, which is what a second thread does.
"""
import threading

import pytest
import torch

from model.module import RotaryPositionalEmbedding

DIM = 8


def interleave(monkeypatch, rope, first_len, second_len):
    """Build the table for ``first_len``; in its middle run a whole build for ``second_len``."""
    real_outer = torch.outer
    entered = []

    def outer(a, b):
        if not entered:
            entered.append(True)
            rope._update_cos_sin_cache(torch.zeros(1), second_len)
        return real_outer(a, b)

    monkeypatch.setattr(torch, "outer", outer)
    try:
        return rope._update_cos_sin_cache(torch.zeros(1), first_len)
    finally:
        monkeypatch.setattr(torch, "outer", real_outer)


@pytest.mark.parametrize("first_len,second_len", [(5, 8), (8, 5), (3, 16)])
def test_after_two_interleaved_builds_each_length_gets_its_own_table(monkeypatch, first_len, second_len):
    rope, fresh = RotaryPositionalEmbedding(DIM), RotaryPositionalEmbedding(DIM)
    cos, sin = interleave(monkeypatch, rope, first_len, second_len)
    assert cos.shape[-2] == sin.shape[-2] == first_len  # the caller's own table
    for length in (second_len, first_len, second_len):
        cos, sin = rope._update_cos_sin_cache(torch.zeros(1), length)
        expected_cos, expected_sin = fresh._update_cos_sin_cache(torch.zeros(1), length)
        assert cos.shape == expected_cos.shape
        assert torch.equal(cos, expected_cos) and torch.equal(sin, expected_sin)


def test_a_forward_after_the_interleaving_equals_a_fresh_module(monkeypatch):
    rope, fresh = RotaryPositionalEmbedding(DIM), RotaryPositionalEmbedding(DIM)
    interleave(monkeypatch, rope, 5, 8)
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 8, DIM), torch.randn(1, 2, 8, DIM)
    got, expected = rope(q, k), fresh(q, k)
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def test_the_cache_is_still_a_cache_and_its_attributes_keep_their_meaning():
    rope = RotaryPositionalEmbedding(DIM)
    first = rope._update_cos_sin_cache(torch.zeros(1), 6)
    again = rope._update_cos_sin_cache(torch.zeros(1), 6)
    assert again[0] is first[0] and again[1] is first[1]  # no rebuild for the same length
    assert rope.seq_len_cached == 6 and rope.cos_cached is first[0] and rope.sin_cached is first[1]
    assert first[0].dtype == first[1].dtype == torch.float32


def test_threads_with_different_lengths_on_one_module_get_right_tables():
    """A stress run; the deterministic cases above are the red and green of the change."""
    rope, fresh = RotaryPositionalEmbedding(DIM), RotaryPositionalEmbedding(DIM)
    expected = {length: fresh._update_cos_sin_cache(torch.zeros(1), length)[0].clone() for length in (4, 9, 17)}
    failures = []

    def worker(length):
        for _ in range(300):
            cos, _ = rope._update_cos_sin_cache(torch.zeros(1), length)
            if cos.shape != expected[length].shape or not torch.equal(cos, expected[length]):
                failures.append(length)
                return

    threads = [threading.Thread(target=worker, args=(length,)) for length in (4, 9, 17) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == []
