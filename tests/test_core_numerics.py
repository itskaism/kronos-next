"""Tiny real-module numerical contracts; no checkpoint downloads or training."""
import io

import pytest
import torch

from model.kronos import Kronos, KronosTokenizer
from model.module import DependencyAwareLayer, RotaryPositionalEmbedding


def tiny_pair(dropout=0.0, device="cpu"):
    model = Kronos(
        s1_bits=2, s2_bits=2, n_layers=1, d_model=16, n_heads=4,
        ff_dim=32, ffn_dropout_p=dropout, attn_dropout_p=dropout,
        resid_dropout_p=dropout, token_dropout_p=dropout, learn_te=True,
    ).to(device)
    tokenizer = KronosTokenizer(
        d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=2,
        n_dec_layers=2, ffn_dropout_p=dropout, attn_dropout_p=dropout,
        resid_dropout_p=dropout, s1_bits=2, s2_bits=2, beta=0.25,
        gamma0=1.0, gamma=1.0, zeta=1.0, group_size=2,
    ).to(device)
    return model, tokenizer


@pytest.mark.parametrize("length", [1, 3, 7])
@pytest.mark.parametrize("query_len", [1, 2])
@pytest.mark.parametrize("training", [False, True])
def test_masked_suffix_query_matches_full_query_values_and_gradients(length, query_len, training):
    query_len = min(query_len, length)
    torch.manual_seed(913)
    layer = DependencyAwareLayer(16).double().train(training)
    hidden = torch.randn(2, length, 16, dtype=torch.float64, requires_grad=True)
    siblings = torch.randn(2, length, 16, dtype=torch.float64, requires_grad=True)
    padding = torch.zeros(2, length, dtype=torch.bool)
    if length > 1:
        padding[0, 1::2] = True
        padding[1, 2::2] = True
    full = layer(hidden, siblings, padding)[:, -query_len:]
    suffix = layer(hidden, siblings[:, -query_len:], padding)
    assert suffix.shape == (2, query_len, 16)
    torch.testing.assert_close(suffix, full, atol=1e-6, rtol=1e-6)
    weights = torch.randn_like(full)
    inputs = (hidden, siblings, *layer.parameters())
    full_grads = torch.autograd.grad((full * weights).sum(), inputs)
    suffix_grads = torch.autograd.grad((suffix * weights).sum(), inputs)
    for expected, actual in zip(full_grads, suffix_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_decode_s2_matches_teacher_forced_last_row():
    torch.manual_seed(41)
    model, _ = tiny_pair()
    model.eval()
    s1, s2, targets = torch.randint(0, 4, (3, 2, 5))
    padding = torch.tensor([[False, True, False, False, True], [False, False, True, False, False]])
    expected_s1, expected_s2 = model(s1, s2, padding_mask=padding, use_teacher_forcing=True, s1_targets=targets)
    actual_s1, context = model.decode_s1(s1, s2, padding_mask=padding)
    actual_s2 = model.decode_s2(context, targets[:, -1:], padding_mask=padding)
    assert actual_s2.shape == (2, 1, 4)
    torch.testing.assert_close(actual_s1, expected_s1)
    torch.testing.assert_close(actual_s2, expected_s2[:, -1:], atol=1e-6, rtol=1e-5)


def _rope_reference(values, start):
    # Explicit position-frequency formula independent of the implementation's cache.
    dim = values.shape[-1]
    frequency = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=values.device).float() / dim))
    positions = torch.arange(start, start + values.shape[-2], device=values.device).float()
    phase = positions[:, None] * frequency[None, :]
    phase = torch.cat([phase, phase], dim=-1)[None, None]
    left, right = values.chunk(2, dim=-1)
    return values * phase.cos().to(values.dtype) + torch.cat([-right, left], dim=-1) * phase.sin().to(values.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rope_uses_separate_positions_and_fp32_phases_after_dtype_moves(dtype):
    torch.manual_seed(33)
    rope = RotaryPositionalEmbedding(16)
    q = torch.randn(2, 2, 2, 16)
    k = torch.randn(2, 2, 4097, 16)
    rope(q, k)  # Populate a cache before changing model dtype.
    rope.to(dtype=dtype)
    assert rope.inv_freq.dtype == torch.float32
    q, k = q.to(dtype), k.to(dtype)
    actual_q, actual_k = rope(q, k)
    assert actual_q.dtype == actual_k.dtype == dtype
    torch.testing.assert_close(actual_q, _rope_reference(q, 4095), atol=0, rtol=0)
    torch.testing.assert_close(actual_k, _rope_reference(k, 0), atol=0, rtol=0)
    assert rope.cos_cached.dtype == rope.sin_cached.dtype == torch.float32
    # A second dtype at the same length must not inherit the previous output dtype.
    actual_q, actual_k = rope(q.float(), k.float())
    torch.testing.assert_close(actual_q, _rope_reference(q.float(), 4095), atol=0, rtol=0)
    torch.testing.assert_close(actual_k, _rope_reference(k.float(), 0), atol=0, rtol=0)


def test_rope_rejects_queries_without_corresponding_key_positions():
    rope = RotaryPositionalEmbedding(4)
    with pytest.raises(ValueError, match="query length"):
        rope(torch.zeros(1, 1, 3, 4), torch.zeros(1, 1, 2, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for device migration")
def test_rope_cache_follows_cpu_cuda_and_dtype_migration():
    rope = RotaryPositionalEmbedding(16)
    q, k = torch.randn(2, 2, 1, 16), torch.randn(2, 2, 513, 16)
    rope(q, k)
    rope.cuda().bfloat16()
    q_gpu, k_gpu = q.cuda().bfloat16(), k.cuda().bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual_q, actual_k = rope(q_gpu, k_gpu)
    torch.testing.assert_close(actual_q, _rope_reference(q_gpu, 512), atol=0, rtol=0)
    torch.testing.assert_close(actual_k, _rope_reference(k_gpu, 0), atol=0, rtol=0)
    assert rope.cos_cached.device.type == "cuda"
    rope.cpu().float()
    actual_q, actual_k = rope(q, k)
    torch.testing.assert_close(actual_q, _rope_reference(q, 512))
    torch.testing.assert_close(actual_k, _rope_reference(k, 0))
    assert rope.cos_cached.device.type == "cpu"


def _attention_shapes(prefix):
    shapes = {prefix + "rotary.inv_freq": (2,)}
    for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
        shapes[prefix + projection + ".weight"] = (16, 16)
        shapes[prefix + projection + ".bias"] = (16,)
    return shapes


def _block_shapes(prefix):
    shapes = _attention_shapes(prefix + "self_attn.")
    shapes.update({prefix + "norm1.weight": (16,), prefix + "norm2.weight": (16,)})
    for name, shape in (("w1", (32, 16)), ("w3", (32, 16)), ("w2", (16, 32))):
        shapes[prefix + "ffn." + name + ".weight"] = shape
    return shapes


def test_checkpoint_keys_shapes_and_strict_reload_remain_stable():
    torch.manual_seed(19)
    model, tokenizer = tiny_pair()
    model_shapes = {
        "embedding.emb_s1.weight": (4, 16), "embedding.emb_s2.weight": (4, 16),
        "embedding.fusion_proj.weight": (16, 32), "embedding.fusion_proj.bias": (16,),
        "norm.weight": (16,), "dep_layer.norm.weight": (16,),
        "head.proj_s1.weight": (4, 16), "head.proj_s1.bias": (4,),
        "head.proj_s2.weight": (4, 16), "head.proj_s2.bias": (4,),
    }
    for name, count in (("minute", 60), ("hour", 24), ("weekday", 7), ("day", 32), ("month", 13)):
        model_shapes[f"time_emb.{name}_embed.weight"] = (count, 16)
    model_shapes.update(_block_shapes("transformer.0."))
    model_shapes.update(_attention_shapes("dep_layer.cross_attn."))
    tokenizer_shapes = {"tokenizer.bsq.basis": (4,), "tokenizer.bsq.group_basis": (2,)}
    for name, shape in (("embed", (16, 6)), ("head", (6, 16)), ("quant_embed", (4, 16)),
                        ("post_quant_embed_pre", (16, 2)), ("post_quant_embed", (16, 4))):
        tokenizer_shapes[name + ".weight"] = shape
        tokenizer_shapes[name + ".bias"] = (shape[0],)
    tokenizer_shapes.update(_block_shapes("encoder.0."))
    tokenizer_shapes.update(_block_shapes("decoder.0."))
    # Running both paths must not persist derived RoPE/codebook caches.
    tokens = torch.zeros(2, 5, dtype=torch.long)
    model(tokens, tokens, use_teacher_forcing=True, s1_targets=tokens)
    tokenizer(torch.randn(2, 5, 6))
    restored_pair = tiny_pair()
    for module, restored, shapes in zip((model, tokenizer), restored_pair, (model_shapes, tokenizer_shapes)):
        state = module.state_dict()
        assert {name: tuple(value.shape) for name, value in state.items()} == shapes
        for name, value in state.items():
            assert value.dtype == (torch.int64 if name.endswith(("bsq.basis", "bsq.group_basis")) else torch.float32)
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        for name, value in state.items():
            torch.testing.assert_close(restored.state_dict()[name], value)
