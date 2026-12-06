"""Exact-batch cache controls, including mutation and eviction boundaries."""
import copy

import pytest
import torch

from finetune.utils.token_cache import FrozenTokenCache, build_token_cache, resolve_token_cache
from finetune.utils.predictor_options import encode_frozen
from tests.test_core_numerics import tiny_pair


def cache(*, budget=1024, entries=128, identity=None):
    _, tokenizer = tiny_pair(dropout=0.)
    tokenizer.eval().requires_grad_(False)
    return FrozenTokenCache(tokenizer, max_bytes=budget, max_entries=entries,
                            identity=identity or {'source_sha256': 'fixture', 'lookback': 4, 'clip': 5.})


def test_hit_equals_real_encoding_without_changing_rng_or_exposing_cache_storage(monkeypatch):
    memo = cache()
    values = torch.randn(2, 5, 6)
    expected = tuple(encode_frozen(memo.tokenizer, values))
    state = torch.get_rng_state()
    first = memo.encode(values)
    assert torch.equal(torch.get_rng_state(), state)
    first[0].fill_(999)
    def forbidden(*args, **kwargs):
        raise AssertionError('An exact repeated window batch must hit')
    monkeypatch.setattr(memo.tokenizer, 'encode', forbidden)
    second = memo.encode(values)
    for left, right in zip(expected, second):
        assert torch.equal(left, right)
    second[1].fill_(999)
    assert torch.equal(memo.encode(values)[1], expected[1])
    assert memo.stats()['hits'] == 2 and memo.stats()['misses'] == 1


def test_values_batch_shape_and_source_normalization_are_bound():
    memo = cache()
    values = torch.randn(2, 5, 6)
    memo.encode(values)
    changed = values.clone()
    changed[0, 0, 0] += .01
    memo.encode(changed)
    memo.encode(values.flip(0))
    memo.encode(values[:1])
    assert memo.stats()['misses'] == 4
    for identity in ({'source_sha256': 'different', 'lookback': 4, 'clip': 5.},
                     {'source_sha256': 'fixture', 'lookback': 3, 'clip': 5.}):
        other = FrozenTokenCache(memo.tokenizer, max_bytes=1024, identity=identity)
        assert memo.identity_sha256 != other.identity_sha256


@pytest.mark.parametrize('mutation', ['copy', 'data', 'train', 'unfreeze', 'config', 'attention'])
def test_changed_tokenizer_is_rejected_before_serving_cached_tokens(mutation):
    memo = cache()
    values = torch.randn(2, 5, 6)
    memo.encode(values)
    parameter = next(memo.tokenizer.parameters())
    if mutation == 'copy':
        with torch.no_grad():
            parameter.add_(.01)
    elif mutation == 'data':
        parameter.data.add_(.01)
    elif mutation == 'train':
        memo.tokenizer.train()
    elif mutation == 'unfreeze':
        parameter.requires_grad_(True)
    elif mutation == 'config':
        memo.tokenizer._hub_mixin_config['ffn_dropout_p'] = .1
    else:
        memo.tokenizer.encoder[0].self_attn.n_heads = 2
    with pytest.raises(ValueError, match='tokenizer'):
        memo.encode(values)
    assert memo.stats()['hits'] == 0


def test_growing_normal_rope_tables_does_not_invalidate_fixed_configuration():
    memo = cache(budget=4096)
    short = torch.randn(2, 3, 6)
    expected = memo.encode(short)
    memo.encode(torch.randn(2, 8, 6))
    actual = memo.encode(short)
    assert all(torch.equal(left, right) for left, right in zip(actual, expected))
    assert memo.stats()['hits'] == 1 and memo.stats()['misses'] == 2


def test_byte_budget_and_lru_entry_limit_are_enforced():
    # Two int64 token arrays of shape [2,5] need exactly 160 payload bytes.
    memo = cache(budget=320, entries=2)
    values = [torch.randn(2, 5, 6) for _ in range(3)]
    memo.encode(values[0])
    memo.encode(values[1])
    memo.encode(values[0])  # Make row 1 the least recently used batch.
    memo.encode(values[2])
    assert memo.stats()['token_bytes'] == 320
    assert memo.stats()['entries'] == 2 and memo.stats()['evictions'] == 1
    memo.encode(values[1])
    assert memo.stats()['misses'] == 4
    too_small = cache(budget=159)
    too_small.encode(values[0])
    too_small.encode(values[0])
    assert too_small.stats()['entries'] == 0 and too_small.stats()['token_bytes'] == 0
    assert too_small.stats()['misses'] == 2


@pytest.mark.parametrize('config', [
    {'token_cache_max_bytes': -1}, {'token_cache_max_bytes': True},
    {'token_cache_max_entries': 0}, {'token_cache_max_entries': 4097},
])
def test_invalid_limits_fail(config):
    with pytest.raises(ValueError, match='token_cache_'):
        resolve_token_cache(config)


def test_default_disabled_needs_no_source_or_cache_allocation():
    assert build_token_cache(None, {}, []) is None


def test_repeated_validation_reuses_exact_batches_without_changing_owned_ce():
    from torch.utils.data import DataLoader, TensorDataset
    from finetune_csv.forecast_validation import deterministic_ce
    model, tokenizer = tiny_pair(dropout=0.)
    tokenizer.eval().requires_grad_(False)
    values = torch.randn(3, 5, 6)
    stamps = torch.ones(3, 5, 5)
    excluded = torch.zeros(3, 5, dtype=torch.bool)
    excluded[:, :3] = True
    loader = DataLoader(TensorDataset(values, stamps, excluded), batch_size=2)
    memo = FrozenTokenCache(tokenizer, max_bytes=1024, identity={'lookback': 3})
    expected = deterministic_ce(model, tokenizer, loader, 'cpu')
    first = deterministic_ce(model, tokenizer, loader, 'cpu', token_cache=memo)
    second = deterministic_ce(model, tokenizer, loader, 'cpu', token_cache=memo)
    assert first == second == expected
    assert memo.stats()['hits'] == 2 and memo.stats()['misses'] == 2
