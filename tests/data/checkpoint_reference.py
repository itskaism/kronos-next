"""Eager equation reference for the pinned checkpoint's inference architecture.

Only plain tensors/configuration enter this oracle. It never calls production
model modules, tokenization, SDPA, sampling, normalization or forecast helpers.
Attention is explicit QK^T -> causal softmax -> V, including suffix-aligned
cross-attention. Greedy IDs use argmax, not the production sampling path.
Rotary frequencies are checkpoint inputs; equivalent FP32 formulas can differ.
This checks implementation parity, not prediction quality on a market.
"""

import math

import numpy as np
import torch


def _linear(weights, name, values):
    result = values @ weights[name + ".weight"].T
    bias = weights.get(name + ".bias")
    return result if bias is None else result + bias


def _rms(weights, name, values):
    denominator = torch.sqrt((values * values).mean(dim=-1, keepdim=True) + 1e-5)
    return (values / denominator) * weights[name + ".weight"]


def _rotate(values, positions, frequencies):
    angles = positions[:, None] * frequencies[None, :]
    cosine, sine = angles.cos(), angles.sin()
    left, right = values.chunk(2, dim=-1)
    return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1)


def _attention(weights, name, query, context, heads):
    batch, query_count, width = query.shape
    key_count = context.shape[1]
    q = _linear(weights, name + ".q_proj", query).reshape(batch, query_count, heads, -1).transpose(1, 2)
    k = _linear(weights, name + ".k_proj", context).reshape(batch, key_count, heads, -1).transpose(1, 2)
    v = _linear(weights, name + ".v_proj", context).reshape(batch, key_count, heads, -1).transpose(1, 2)
    key_positions = torch.arange(key_count, dtype=torch.float32)
    query_positions = torch.arange(key_count - query_count, key_count, dtype=torch.float32)
    frequencies = weights[name + ".rotary.inv_freq"]
    q = _rotate(q, query_positions, frequencies)
    k = _rotate(k, key_positions, frequencies)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(width // heads)
    future = key_positions[None, :] > query_positions[:, None]
    probabilities = torch.softmax(scores.masked_fill(future, -torch.inf), dim=-1)
    attended = (probabilities @ v).transpose(1, 2).reshape(batch, query_count, width)
    return _linear(weights, name + ".out_proj", attended)


def _blocks(weights, prefix, count, heads, values):
    for index in range(count):
        name = f"{prefix}.{index}"
        normalized = _rms(weights, name + ".norm1", values)
        values = values + _attention(weights, name + ".self_attn", normalized, normalized, heads)
        normalized = _rms(weights, name + ".norm2", values)
        gate = _linear(weights, name + ".ffn.w1", normalized)
        hidden = gate * torch.sigmoid(gate) * _linear(weights, name + ".ffn.w3", normalized)
        values = values + _linear(weights, name + ".ffn.w2", hidden)
    return values


def encode(weights, config, values):
    hidden = _linear(weights, "embed", values)
    hidden = _blocks(weights, "encoder", config["n_enc_layers"] - 1, config["n_heads"], hidden)
    positive = _linear(weights, "quant_embed", hidden) > 0
    split = config["s1_bits"]
    # Quantizer bit zero is the least significant bit of each subtoken.
    return tuple(sum(bits[..., bit].long() * (2 ** bit) for bit in range(bits.shape[-1]))
                 for bits in (positive[..., :split], positive[..., split:]))


def decode(weights, config, pre, post):
    bits = []
    for ids, width in ((pre, config["s1_bits"]), (post, config["s2_bits"])):
        bits.extend(((ids // (2 ** bit)) % 2).float() * 2 - 1 for bit in range(width))
    quantized = torch.stack(bits, dim=-1) / math.sqrt(len(bits))
    hidden = _linear(weights, "post_quant_embed", quantized)
    hidden = _blocks(weights, "decoder", config["n_dec_layers"] - 1, config["n_heads"], hidden)
    return _linear(weights, "head", hidden)


def decode_s1(weights, config, pre, post, stamps):
    width = config["d_model"]
    embedded = torch.cat((weights["embedding.emb_s1.weight"][pre],
                          weights["embedding.emb_s2.weight"][post]), dim=-1) * math.sqrt(width)
    hidden = _linear(weights, "embedding.fusion_proj", embedded)
    temporal = []
    suffix = ".weight" if config["learn_te"] else ".emb.weight"
    for field, column in (("hour", 1), ("weekday", 2), ("day", 3), ("month", 4), ("minute", 0)):
        temporal.append(weights[f"time_emb.{field}_embed{suffix}"][stamps[..., column].long()])
    hidden = hidden + sum(temporal)
    hidden = _blocks(weights, "transformer", config["n_layers"], config["n_heads"], hidden)
    hidden = _rms(weights, "norm", hidden)
    return _linear(weights, "head.proj_s1", hidden), hidden


def decode_s2(weights, context, pre):
    sibling = weights["embedding.emb_s1.weight"][pre]
    # The dependency layer has four heads, independently of the backbone.
    attended = _attention(weights, "dep_layer.cross_attn", sibling, context, 4)
    hidden = _rms(weights, "dep_layer.norm", context[:, -pre.shape[1]:] + attended)
    return _linear(weights, "head.proj_s2", hidden)


def time_features(timestamps):
    return torch.tensor([[t.minute, t.hour, t.weekday(), t.day, t.month]
                         for t in timestamps], dtype=torch.float32)[None]


def greedy_forecast(tokenizer_weights, tokenizer_config, model_weights, model_config,
                    values, history_timestamps, future_timestamps, max_context):
    # Float32, population variance and epsilon are the public input contract.
    values = np.asarray(values, dtype=np.float32)
    mean, scale = values.mean(axis=0), values.std(axis=0) + np.float32(1e-5)
    normalized = torch.from_numpy(np.clip((values - mean) / scale, -5, 5))[None]
    pre, post = encode(tokenizer_weights, tokenizer_config, normalized)
    stamps = time_features(list(history_timestamps) + list(future_timestamps))
    horizon = len(future_timestamps)
    for _ in range(horizon):
        end = pre.shape[1]
        start = max(0, end - max_context)
        logits, context = decode_s1(model_weights, model_config, pre[:, start:], post[:, start:], stamps[:, start:end])
        next_pre = logits[:, -1:].argmax(dim=-1)
        next_post = decode_s2(model_weights, context, next_pre).argmax(dim=-1)
        pre = torch.cat((pre, next_pre), dim=1)
        post = torch.cat((post, next_post), dim=1)
    # These regression horizons are shorter than the maximum decode context.
    assert horizon <= max_context
    decoded = decode(tokenizer_weights, tokenizer_config, pre[:, -max_context:], post[:, -max_context:])
    return decoded[0, -horizon:].numpy() * scale + mean


def repair(values):
    """Reference projection without invoking production OHLC repair."""
    return np.column_stack((values[:, 0], values[:, [0, 1, 3]].max(axis=1),
                            values[:, [0, 2, 3]].min(axis=1), values[:, 3],
                            np.maximum(values[:, 4], 0), np.maximum(values[:, 5], 0)))
