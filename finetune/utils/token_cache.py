"""Bounded memoization of immutable FP32 tokenizer inputs, never per-bar tokens.

The cache unit is the complete normalized window batch. Batch shape/order is
part of the key because changing kernel shapes can change quantizer decisions.
Only CPU token payloads are retained; no market data is written to disk.
"""
from collections import OrderedDict
import hashlib
import json

import torch

from kronos_ops.state_identity import constructor_config_digest
from .exact_resume import architecture_identity, json_digest, state_digest
from .predictor_options import encode_frozen


def resolve_token_cache(config):
    values = config if isinstance(config, dict) else vars(config)
    budget = values.get('token_cache_max_bytes', 0)
    entries = values.get('token_cache_max_entries', 128)
    if type(budget) is not int or budget < 0:
        raise ValueError('token_cache_max_bytes must be a nonnegative integer')
    if type(entries) is not int or not 1 <= entries <= 4096:
        raise ValueError('token_cache_max_entries must be between 1 and 4096')
    return budget, entries


def _versions(tokenizer):
    return tuple((name, id(value), value._version, str(value.dtype), str(value.device), tuple(value.shape))
                 for name, value in tokenizer.state_dict(keep_vars=True).items())


def _stable_architecture(tokenizer):
    architecture = architecture_identity(tokenizer)
    for module in architecture:
        # RoPE table allocation grows during ordinary encoding; its current
        # cached length is runtime bookkeeping rather than token semantics.
        if module['type'] == 'model.module.RotaryPositionalEmbedding':
            for name in ('seq_len_cached', 'cos_cached', 'sin_cached', 'signed_sin_cached'):
                module['settings'].pop(name, None)
    return architecture


class FrozenTokenCache:
    """Per-process exact-batch cache, refusing a changed or trainable tokenizer."""

    def __init__(self, tokenizer, *, max_bytes, max_entries=128, identity):
        self.max_bytes, self.max_entries = resolve_token_cache({
            'token_cache_max_bytes': max_bytes, 'token_cache_max_entries': max_entries})
        self.tokenizer = tokenizer
        self._validate_frozen()
        self._versions = _versions(tokenizer)
        self.identity = {
            'schema': 2, 'unit': 'exact_normalized_window_batch',
            'tokenizer_state_sha256': state_digest(tokenizer),
            'tokenizer_config_sha256': constructor_config_digest(tokenizer),
            'tokenizer_architecture': _stable_architecture(tokenizer),
            'normalization_and_sources': identity,
            'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'tokenizer_precision': 'fp32',
        }
        self.identity = json.loads(json.dumps(self.identity, sort_keys=True, allow_nan=False))
        self.identity_sha256 = json_digest(self.identity)
        self._entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0

    def _validate_frozen(self):
        if any(module.training for module in self.tokenizer.modules()):
            raise ValueError('Token cache requires an eval-mode tokenizer')
        if any(parameter.requires_grad for parameter in self.tokenizer.parameters()):
            raise ValueError('Token cache requires a frozen tokenizer')
        if any(value.is_floating_point() and value.dtype != torch.float32
               for value in self.tokenizer.state_dict().values()):
            raise ValueError('Token cache requires FP32 tokenizer state')

    def encode(self, values):
        self._validate_frozen()
        if (constructor_config_digest(self.tokenizer) != self.identity['tokenizer_config_sha256']
                or _stable_architecture(self.tokenizer) != self.identity['tokenizer_architecture']):
            raise ValueError('Frozen tokenizer configuration changed; discard its token cache')
        if _versions(self.tokenizer) != self._versions:
            raise ValueError('Frozen tokenizer state changed; discard its token cache')
        # Tensor versions catch normal writes; the digest also catches .data
        # writes that bypass version counters. Integrity has a measurable cost.
        if state_digest(self.tokenizer) != self.identity['tokenizer_state_sha256']:
            raise ValueError('Frozen tokenizer state changed; discard its token cache')
        if values.requires_grad or values.ndim != 3 or values.dtype != torch.float32:
            raise ValueError('Token cache inputs must be normalized FP32 [batch, window, features] without gradients')
        if not values.numel():
            raise ValueError('Token cache inputs must be nonempty')
        context = {
            'identity': self.identity_sha256, 'shape': list(values.shape), 'stride': list(values.stride()),
            'device': str(values.device), 'deterministic': torch.are_deterministic_algorithms_enabled(),
            'tf32': torch.backends.cuda.matmul.allow_tf32,
        }
        digest = hashlib.sha256(json_digest(context).encode())
        digest.update(values.detach().cpu().contiguous().numpy().tobytes())
        key = digest.hexdigest()
        if key in self._entries:
            self.hits += 1
            tokens = self._entries.pop(key)
            self._entries[key] = tokens
            # Callers never receive storage owned by the cache, even on CPU.
            return tuple(token.to(values.device).clone() for token in tokens)
        self.misses += 1
        tokens = tuple(encode_frozen(self.tokenizer, values))
        size = sum(token.numel() * token.element_size() for token in tokens)
        if size <= self.max_bytes:
            while self._entries and (self.bytes + size > self.max_bytes or len(self._entries) >= self.max_entries):
                _, removed = self._entries.popitem(last=False)
                self.bytes -= sum(token.numel() * token.element_size() for token in removed)
                self.evictions += 1
            self._entries[key] = tuple(token.detach().cpu().clone() for token in tokens)
            self.bytes += size
        return tokens

    def stats(self):
        return {'identity_sha256': self.identity_sha256, 'hits': self.hits, 'misses': self.misses,
                'evictions': self.evictions, 'entries': len(self._entries), 'token_bytes': self.bytes,
                'max_bytes': self.max_bytes, 'max_entries': self.max_entries}


def build_token_cache(tokenizer, config, datasets):
    values = config if isinstance(config, dict) else vars(config)
    budget, entries = resolve_token_cache(values)
    if not budget:
        return None
    identity = {
        'sources': [{'source_sha256': item.source_digest, 'cohort': item.cohort_identity} for item in datasets],
        'normalization': 'lookback_mean_std_clip', 'lookback_window': values.get('lookback_window'),
        'predict_window': values.get('predict_window'), 'clip': values.get('clip', 5.0), 'eps': 1e-5,
        'multitimeframe_manifest': values.get('multitimeframe_manifest'),
    }
    return FrozenTokenCache(tokenizer, max_bytes=budget, max_entries=entries, identity=identity)


def cached_encode(tokenizer, values, cache=None):
    return encode_frozen(tokenizer, values) if cache is None else cache.encode(values)
