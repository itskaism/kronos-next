"""The dependency head reuses only unchanged prefix projections."""
import pytest
import torch

from model import KronosPredictor
from tests.test_core_numerics import tiny_pair
from tests.test_core_paths_cache import inputs


@torch.no_grad()
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("query_length", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dependency_append_cache_matches_full_context(batch, query_length, dtype):
    torch.manual_seed(503)
    model, _ = tiny_pair()
    model.eval().to(dtype=dtype)
    # Context rows are fixed while new rows append, as in cached trunk decoding.
    context = torch.randn(batch, 9, model.d_model, dtype=dtype)
    sibling = torch.randint(0, 4, (batch, 9))
    cache = None
    for end in (2, 3, 5, 9):
        expected = model.decode_s2(context[:, :end], sibling[:, end - query_length:end])
        actual, cache = model.decode_s2_cached(context[:, :end], sibling[:, end - query_length:end], cache, 9)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        assert cache["length"] == end


def test_dependency_cache_projects_shared_prefill_and_only_new_rows_until_slide():
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    projected = []
    hook = model.dep_layer.cross_attn.k_proj.register_forward_pre_hook(
        lambda module, values: projected.append(tuple(values[0].shape[:2])))
    try:
        x, xs, ys = [value.numpy() for value in inputs(2, 2, 6)]
        predictor.generate(x, xs, ys, 6, 1., 0, 1., 3, False, seed=17, use_cache=True)
    finally:
        hook.remove()
    # Six sampled paths share the two-series prefill. The three later sliding
    # windows must deliberately reproject their entire four-row contexts.
    assert projected == [(2, 2), (6, 1), (6, 1), (6, 4), (6, 4), (6, 4)]


@torch.no_grad()
def test_dependency_cache_refuses_mode_capacity_shrink_and_precision_changes():
    model, _ = tiny_pair()
    context = torch.randn(2, 4, model.d_model)
    with pytest.raises(ValueError, match="eval mode"):
        model.prepare_s2_cache(context, None, 4)
    model.eval()
    cache = model.prepare_s2_cache(context[:, :2], None, 4)
    with pytest.raises(ValueError, match="cannot slide"):
        model.prepare_s2_cache(context[:, :1], cache, 4)
    with pytest.raises(ValueError, match="capacity"):
        model.prepare_s2_cache(context, cache, 3)
    with pytest.raises(ValueError, match="shape or device"):
        model.prepare_s2_cache(context[:1, :3], cache, 4)
    model.double()
    with pytest.raises(ValueError, match="precision"):
        model.prepare_s2_cache(context[:, :3].double(), cache, 4)
