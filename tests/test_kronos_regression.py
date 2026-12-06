"""Pinned-checkpoint equation parity on invented data, never a market-quality gate."""

import math

import numpy as np
import pytest
import torch

from model import KronosPredictor
from tests.checkpoint_targets import load_verified_checkpoint_models
from tests.data import checkpoint_reference as reference
from tests.data.synthetic_financial import FEATURE_NAMES, synthetic_bars

pytestmark = pytest.mark.checkpoint

MAX_CONTEXT = 512
SEED = 123


@pytest.fixture(scope="module")
def checkpoint_models():
    models = load_verified_checkpoint_models()
    for model in models.values():
        model.cpu().eval()
    return models


def _reference_inputs(models):
    tokenizer, model = models["tokenizer"], models["checkpoint"]
    return (tokenizer.state_dict(), tokenizer._hub_mixin_config,
            model.state_dict(), model._hub_mixin_config)


@pytest.mark.parametrize("context_len", [256, 512])
def test_checkpoint_tokenizer_and_logits_match_equation_reference(checkpoint_models, context_len):
    """Check the stages independently so matching end prices cannot mask errors."""
    tokenizer = checkpoint_models["tokenizer"]
    model = checkpoint_models["checkpoint"]
    tw, tc, mw, mc = _reference_inputs(checkpoint_models)
    bars = synthetic_bars(context_len)
    values = bars[FEATURE_NAMES].to_numpy(dtype=np.float32)
    normalized = torch.from_numpy(np.clip((values - values.mean(axis=0)) /
                                         (values.std(axis=0) + 1e-5), -5, 5))[None]
    stamps = reference.time_features(bars["timestamps"])
    with torch.no_grad():
        expected_pre, expected_post = reference.encode(tw, tc, normalized)
        actual_pre, actual_post = tokenizer.encode(normalized, half=True)
        torch.testing.assert_close(actual_pre, expected_pre, rtol=0, atol=0)
        torch.testing.assert_close(actual_post, expected_post, rtol=0, atol=0)
        expected_decoded = reference.decode(tw, tc, expected_pre, expected_post)
        actual_decoded = tokenizer.decode([expected_pre, expected_post], half=True)
        torch.testing.assert_close(actual_decoded, expected_decoded, rtol=1e-5, atol=1e-5)
        expected_logits, expected_context = reference.decode_s1(mw, mc, expected_pre, expected_post, stamps)
        actual_logits, actual_context = model.decode_s1(expected_pre, expected_post, stamps)
        torch.testing.assert_close(actual_context, expected_context, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-5)
        # A one-row query must attend over the full context, not only key zero.
        sibling = expected_logits[:, -1:].argmax(dim=-1)
        expected_s2 = reference.decode_s2(mw, expected_context, sibling)
        actual_s2 = model.decode_s2(actual_context, sibling)
        torch.testing.assert_close(actual_s2, expected_s2, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual_s2.argmax(dim=-1), expected_s2.argmax(dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("context_len", [256, 512])
@pytest.mark.parametrize("horizon,offset", [(8, 0), (30, 0), (30, 17), (30, 33), (30, 49)])
def test_kronos_predictor_matches_independent_greedy_rollout(checkpoint_models, context_len, horizon, offset):
    """Retain both context lengths, eight-step parity and four 30-step windows.

    Unlike historical CSV/MSE goldens, the expected path comes from a separate
    equation implementation, not from running this predictor to bless its output.
    Long windows exercise both append and sliding-context recomputation.
    """
    bars = synthetic_bars(offset + context_len + horizon)
    context = bars.iloc[offset:offset + context_len]
    future = bars["timestamps"].iloc[offset + context_len:]
    values = context[FEATURE_NAMES]
    timestamps = context["timestamps"]
    tokenizer, model = checkpoint_models["tokenizer"], checkpoint_models["checkpoint"]
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=MAX_CONTEXT)
    with torch.no_grad():
        expected = reference.greedy_forecast(*_reference_inputs(checkpoint_models),
                                             values.to_numpy(), timestamps, future, MAX_CONTEXT)
        forecast = predictor.forecast(df=values, x_timestamp=timestamps, y_timestamp=future,
                                      pred_len=horizon, T=1.0, top_k=1, top_p=1.0,
                                      verbose=False, sample_count=1, seed=SEED)
    assert forecast.raw_paths.shape == (1, 1, horizon, len(FEATURE_NAMES))
    assert np.isfinite(forecast.raw_paths).all()
    # Keep the original price-parity relative tolerance; no market-error target.
    np.testing.assert_allclose(forecast.raw_paths[0, 0], expected, rtol=1e-5, atol=0)
    np.testing.assert_allclose(forecast.repaired_paths[0, 0], reference.repair(expected), rtol=1e-5, atol=0)
    assert list(forecast.mean_frame(kind="raw").index) == list(future)
    assert list(forecast.mean_frame(kind="raw").columns) == FEATURE_NAMES


@pytest.mark.parametrize("context_len", [256, 512])
def test_checkpoint_cached_paths_match_equation_reference(checkpoint_models, context_len):
    """The opt-in cache must preserve parity before and after its window slides."""
    horizon = 8
    bars = synthetic_bars(context_len + horizon)
    context, future = bars.iloc[:context_len], bars["timestamps"].iloc[context_len:]
    predictor = KronosPredictor(checkpoint_models["checkpoint"], checkpoint_models["tokenizer"],
                                device="cpu", max_context=MAX_CONTEXT)
    with torch.no_grad():
        expected = reference.greedy_forecast(*_reference_inputs(checkpoint_models),
                                             context[FEATURE_NAMES].to_numpy(), context["timestamps"],
                                             future, MAX_CONTEXT)
        result = predictor.forecast(context[FEATURE_NAMES], context["timestamps"], future,
                                    pred_len=horizon, top_k=1, top_p=1.0, seed=SEED,
                                    sample_count=1, verbose=False, use_cache=True)
    assert result.metadata["cache"]["used"] is True
    np.testing.assert_allclose(result.raw_paths[0, 0], expected, rtol=1e-5, atol=0)


def test_checkpoint_dependency_cache_matches_equation_reference(checkpoint_models):
    """Projected prefix reuse retains the pinned head's causal suffix positions."""
    model = checkpoint_models["checkpoint"]
    tw, tc, mw, mc = _reference_inputs(checkpoint_models)
    bars = synthetic_bars(264)
    values = bars[FEATURE_NAMES].to_numpy(dtype=np.float32)
    normalized = torch.from_numpy(np.clip((values - values.mean(axis=0)) /
                                         (values.std(axis=0) + 1e-5), -5, 5))[None]
    stamps = reference.time_features(bars["timestamps"])
    with torch.no_grad():
        pre, post = reference.encode(tw, tc, normalized)
        logits, context = reference.decode_s1(mw, mc, pre, post, stamps)
        cache = None
        for end in (256, 257, 264):
            siblings = logits[:, end - 2:end].argmax(dim=-1)
            expected = reference.decode_s2(mw, context[:, :end], siblings)
            actual, cache = model.decode_s2_cached(context[:, :end], siblings, cache, 512)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_reference_attention_has_hand_calculated_causal_suffix_outputs():
    # Zero Q makes every allowed key equiprobable: suffix rows see 2 then 3
    # keys. This example independently detects a top-left cross-attention mask.
    weights = {
        f"attn.{projection}.weight": torch.eye(2)
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj")
    }
    weights["attn.rotary.inv_freq"] = torch.ones(1)
    query = torch.zeros(1, 2, 2)
    context = torch.tensor([[[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]]])
    actual = reference._attention(weights, "attn", query, context, heads=1)
    expected = torch.tensor([[[4.0, 6.0], [6.0, 8.0]]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("frequency", [0.0, math.pi / 2])
def test_reference_attention_uses_checkpoint_rotary_frequencies(frequency):
    weights = {
        f"attn.{projection}.weight": torch.eye(2)
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj")
    }
    weights["attn.rotary.inv_freq"] = torch.tensor([frequency])
    query = torch.tensor([[[1.0, 0.0]]])
    context = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    actual = reference._attention(weights, "attn", query, context, heads=1)
    # The suffix query is at position one: its scores are cos(frequency), 0.
    first = 1 / (1 + math.exp(-math.cos(frequency) / math.sqrt(2)))
    expected = torch.tensor([[[first, 1 - first]]])
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_reference_token_bits_have_hand_calculated_order_and_scale():
    weights = {f"{name}.weight": torch.eye(4)
               for name in ("embed", "quant_embed", "post_quant_embed", "head")}
    config = {"n_enc_layers": 1, "n_dec_layers": 1, "n_heads": 1,
              "s1_bits": 2, "s2_bits": 2}
    pre, post = reference.encode(weights, config, torch.tensor([[[3.0, -2.0, 0.0, 4.0]]]))
    assert pre.item() == 1
    assert post.item() == 2
    decoded = reference.decode(weights, config, pre, post)
    torch.testing.assert_close(decoded, torch.tensor([[[0.5, -0.5, -0.5, 0.5]]]), rtol=0, atol=0)
