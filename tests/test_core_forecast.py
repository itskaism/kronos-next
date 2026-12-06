"""Bounded causal forecasts using real tiny tokenizers and transformers."""
import numpy as np
import pandas as pd
import pytest
import torch

from model.kronos import KronosPredictor, auto_regressive_inference
from tests.test_core_numerics import tiny_pair
from tests.test_core_paths_cache import timestamp_features


@torch.no_grad()
def reference_forecast(tokenizer, model, x, x_stamp, y_stamp, horizon, context=4, samples=2, greedy=True, seed=882):
    """List-based full-prefix AR oracle and explicit per-output causal decoding.

    Unlike production this has no rolling token buffer, single-query s2, or
    output assembly buffer. Short horizons retain the legacy final-window rule.
    """
    generator = torch.Generator(device=x.device).manual_seed(seed)
    x = x.clamp(-5, 5).repeat_interleave(samples, dim=0)
    stamps = torch.cat([x_stamp, y_stamp], dim=1).repeat_interleave(samples, dim=0)
    pre, post = tokenizer.encode(x, half=True)
    history = x.shape[1]
    for i in range(horizon):
        start = max(0, history + i - context)
        logits, hidden = model.decode_s1(pre[:, start:], post[:, start:], stamps[:, start:history + i])
        if greedy:
            next_pre = logits[:, -1].argmax(-1, keepdim=True)
        else:
            next_pre = torch.multinomial(logits[:, -1].softmax(-1), 1, generator=generator)
        # A full-query s2 decode is the training-shaped oracle for last-query inference.
        siblings = logits.argmax(-1)
        siblings[:, -1:] = next_pre
        fine_logits = model.decode_s2(hidden, siblings)[:, -1]
        next_post = fine_logits.argmax(-1, keepdim=True) if greedy else torch.multinomial(fine_logits.softmax(-1), 1, generator=generator)
        pre = torch.cat([pre, next_pre], dim=1)
        post = torch.cat([post, next_post], dim=1)
    if horizon <= context:
        decoded = tokenizer.decode([pre[:, -context:], post[:, -context:]], half=True)
    else:
        rows = []
        for position in range(history, history + horizon):
            start = max(0, position + 1 - context)
            prefix = [pre[:, start:position + 1], post[:, start:position + 1]]
            rows.append(tokenizer.decode(prefix, half=True)[:, -1])
        decoded = torch.stack(rows, dim=1)
    decoded = decoded[:, -horizon:]
    return decoded.reshape(-1, samples, horizon, decoded.shape[-1]).cpu().numpy()


@pytest.mark.parametrize("horizon", [1, 3, 4, 5, 9])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("history", [1, 3, 6])
def test_all_horizon_rows_match_full_query_causal_reference(horizon, batch, history):
    torch.manual_seed(117)
    model, tokenizer = tiny_pair()
    model.eval()
    tokenizer.eval()
    x = torch.randn(batch, history, 6)
    stamps = timestamp_features(batch, history + horizon)
    x_stamp, y_stamp = stamps[:, :history], stamps[:, history:]
    expected = reference_forecast(tokenizer, model, x, x_stamp, y_stamp, horizon)
    actual = auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, 4, horizon,
                                      top_k=1, top_p=1.0, sample_count=2)
    assert actual.shape == expected.shape
    assert actual.shape == (batch, 2, horizon, 6)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    if horizon > 4:
        # Includes the row immediately after a would-be C-sized output boundary.
        np.testing.assert_allclose(actual[:, :, 4], expected[:, :, 4], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("horizon", [3, 9])
def test_forecast_preserves_individual_samples(horizon):
    torch.manual_seed(151)
    model, tokenizer = tiny_pair()
    model.eval()
    tokenizer.eval()
    x = torch.randn(2, 3, 6)
    stamps = timestamp_features(2, 3 + horizon)
    x_stamp, y_stamp = stamps[:, :3], stamps[:, 3:]
    torch.manual_seed(882)
    expected = reference_forecast(tokenizer, model, x, x_stamp, y_stamp, horizon, samples=3, greedy=False)
    torch.manual_seed(882)
    actual = auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, 4, horizon,
                                      top_k=0, top_p=1.0, sample_count=3, seed=882)
    assert actual.shape == (2, 3, horizon, 6)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_tokenizer_decoder_is_causal_within_each_available_prefix():
    torch.manual_seed(51)
    _, tokenizer = tiny_pair()
    tokenizer.eval()
    pre, post = torch.randint(0, 4, (2, 2, 5))
    whole = tokenizer.decode([pre, post], half=True)
    for end in range(1, 6):
        prefix = tokenizer.decode([pre[:, :end], post[:, :end]], half=True)
        torch.testing.assert_close(prefix, whole[:, :end], rtol=1e-5, atol=1e-6)
    changed_pre, changed_post = pre.clone(), post.clone()
    changed_pre[:, 3:] = (changed_pre[:, 3:] + 1) % 4
    changed_post[:, 3:] = (changed_post[:, 3:] + 1) % 4
    changed = tokenizer.decode([changed_pre, changed_post], half=True)
    torch.testing.assert_close(changed[:, :3], whole[:, :3])


@pytest.mark.parametrize("horizon", [1, 3, 4, 5, 9])
def test_predict_and_predict_batch_return_exact_horizon(horizon):
    torch.manual_seed(21)
    model, tokenizer = tiny_pair()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    columns = ["open", "high", "low", "close", "volume", "amount"]
    frame = pd.DataFrame(np.arange(18, dtype=np.float32).reshape(3, 6) + 10, columns=columns)
    frames = [frame, frame.iloc[::-1].reset_index(drop=True) + 7]
    history = pd.Series(pd.date_range("2025-01-01", periods=3, freq="h"))
    future = pd.Series(pd.date_range("2025-01-01 03:00", periods=horizon, freq="h"))
    batched = predictor.forecast_batch(frames, [history] * 2, [future] * 2, horizon,
                                       top_k=1, top_p=1.0, sample_count=2, verbose=False)
    assert batched.raw_paths.shape == (2, 2, horizon, 6)
    for index, frame_i in enumerate(frames):
        result = batched.mean_frame(index)
        single = predictor.predict(frame_i, history, future, horizon,
                                   top_k=1, top_p=1.0, sample_count=2, verbose=False)
        assert result.shape == single.shape == (horizon, 6)
        assert list(result.index) == list(future)
        assert list(result.columns) == columns
        assert np.isfinite(result.to_numpy()).all()
        np.testing.assert_allclose(result.to_numpy(), single.to_numpy(), rtol=1e-5, atol=1e-5)


def test_prediction_disables_dropout_and_restores_mixed_modes():
    torch.manual_seed(9)
    model, tokenizer = tiny_pair(dropout=0.65)
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    model.transformer[0].ffn.eval()
    tokenizer.decoder.eval()
    modules = [*model.modules(), *tokenizer.modules()]
    original_modes = [module.training for module in modules]
    # Negative control: the fixture actually has active stochastic dropout.
    tokens = torch.randint(0, 4, (2, 3))
    torch.manual_seed(1)
    train_logits_a = model.decode_s1(tokens, tokens)[0]
    torch.manual_seed(2)
    train_logits_b = model.decode_s1(tokens, tokens)[0]
    assert not torch.allclose(train_logits_a, train_logits_b)
    x = np.arange(18, dtype=np.float32).reshape(1, 3, 6) / 10
    xs, ys = np.zeros((1, 3, 5), dtype=np.float32), np.zeros((1, 5, 5), dtype=np.float32)
    observed_modes = []
    handles = [module.register_forward_pre_hook(lambda module, args: observed_modes.append(module.training))
               for module in modules]
    try:
        first = predictor.generate(x, xs, ys, 5, 1.0, 1, 1.0, 2, False)
        assert [module.training for module in modules] == original_modes
        second = predictor.generate(x, xs, ys, 5, 1.0, 1, 1.0, 2, False)
    finally:
        for handle in handles:
            handle.remove()
    assert observed_modes and not any(observed_modes)
    np.testing.assert_array_equal(first, second)
    assert [module.training for module in modules] == original_modes
    model.eval()
    tokenizer.eval()
    expected = auto_regressive_inference(tokenizer, model, torch.from_numpy(x), torch.from_numpy(xs),
                                        torch.from_numpy(ys), 4, 5, top_k=1, top_p=1.0, sample_count=2)
    np.testing.assert_allclose(first, expected)


def test_prediction_restores_modes_when_inference_raises(monkeypatch):
    model, tokenizer = tiny_pair(dropout=0.2)
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    model.transformer.eval()
    tokenizer.encoder.eval()
    modules = [*model.modules(), *tokenizer.modules()]
    original_modes = [module.training for module in modules]

    def fail_encode(*args, **kwargs):
        assert not any(module.training for module in modules)
        raise RuntimeError("decoder fixture failure")

    monkeypatch.setattr(tokenizer, "encode", fail_encode)
    with pytest.raises(RuntimeError, match="fixture failure"):
        predictor.generate(np.zeros((1, 3, 6)), np.zeros((1, 3, 5)), np.zeros((1, 5, 5)),
                           5, 1.0, 1, 1.0, 1, False)
    assert [module.training for module in modules] == original_modes
