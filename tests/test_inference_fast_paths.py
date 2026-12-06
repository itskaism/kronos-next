"""Shortcuts in the decoding loop return exactly what the general code returns."""
import pytest
import torch
import torch.nn.functional as F

from model.module import RotaryPositionalEmbedding

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [8, 64, 128])
def test_rope_tables_grown_step_by_step_equal_tables_built_for_each_length(device, dim):
    grown = RotaryPositionalEmbedding(dim).to(device)
    x = torch.zeros(1, device=device)
    for length in [*range(1, 70), 400, 401, 459, 513, 1025]:
        cos, sin = grown._update_cos_sin_cache(x, length)
        expected_cos, expected_sin = RotaryPositionalEmbedding(dim).to(device)._update_cos_sin_cache(x, length)
        assert cos.shape == expected_cos.shape and sin.shape == expected_sin.shape
        assert torch.equal(cos, expected_cos) and torch.equal(sin, expected_sin)
    assert grown.seq_len_cached >= 1025


def test_rope_tables_follow_loaded_frequencies():
    rope = RotaryPositionalEmbedding(8)
    q, k = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 6, 8)
    rope(q, k)
    other = {"inv_freq": rope.inv_freq * 2}
    rope.load_state_dict(other)
    fresh = RotaryPositionalEmbedding(8)
    fresh.load_state_dict(other)
    for actual, expected in zip(rope(q, k[:, :, :4]), fresh(q, k[:, :, :4])):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("heads,head_dim", [(4, 8), (8, 64), (4, 128)])
def test_one_query_attention_is_unchanged_without_its_all_visible_mask(device, heads, head_dim):
    generator = torch.Generator().manual_seed(head_dim)
    for keys in [1, 2, 15, 16, 17, 63, 400, 459, 512]:
        q, k, v = (torch.randn(10, heads, length, head_dim, generator=generator).to(device)
                   for length in (1, keys, keys))
        masked = F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones(1, keys, dtype=torch.bool, device=device))
        assert torch.equal(F.scaled_dot_product_attention(q, k, v), masked)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotation_with_the_signed_sin_table_equals_rotate_half(device, dtype):
    rope = RotaryPositionalEmbedding(64).to(device)
    generator = torch.Generator().manual_seed(17)
    q, k = (torch.randn(3, 4, length, 64, generator=generator).to(device, dtype) for length in (5, 300))
    cos, sin = (table.to(dtype) for table in rope._update_cos_sin_cache(q, 300))

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    actual_q, actual_k = rope(q, k)
    assert torch.equal(actual_q, q * cos[..., -5:, :] + rotate_half(q) * sin[..., -5:, :])
    assert torch.equal(actual_k, k * cos + rotate_half(k) * sin)
