"""Optional predictor LoRA, with explicit frozen-base lineage and merged exports."""
import copy
import math
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file
from .exact_resume import ExactResume, file_digest, state_digest, unwrap


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + torch.nn.functional.linear(torch.nn.functional.linear(x, self.a), self.b) * self.scale


def inject_adapters(model, config):
    cfg = config if isinstance(config, dict) else vars(config)
    rank = cfg.get('adapter_rank', 0)
    if type(rank) is not int or rank < 0:
        raise ValueError('adapter_rank must be a nonnegative integer')
    if not rank:
        return model
    alpha = cfg.get('adapter_alpha', float(rank))
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('adapter_alpha must be finite and positive')
    if hasattr(model, '_adapter_lineage'):
        raise ValueError('Adapters already injected')
    targets = [(name, layer) for name, layer in model.named_modules()
               if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'out_proj', 'w1', 'w2', 'w3'}]
    if not targets:
        raise ValueError('Predictor has no supported adapter targets')
    if any(rank > min(layer.in_features, layer.out_features) for _, layer in targets):
        raise ValueError('adapter_rank exceeds a target dimension')
    lineage = {'schema': 1, 'kind': 'lora', 'base_state_sha256': state_digest(model), 'rank': rank, 'alpha': alpha,
               'targets': [name for name, _ in targets]}
    if getattr(model, 'timeframes', ()):
        lineage['conditioning'] = model.conditioning_identity
    model.requires_grad_(False)
    for name, layer in targets:
        parent_name, _, leaf = name.rpartition('.')
        setattr(model.get_submodule(parent_name), leaf, LowRankLinear(layer, rank, alpha))
    if getattr(model, 'timeframes', ()):
        model.timeframe_embedding.requires_grad_(True)
    model._adapter_lineage = lineage
    return model


def export_inference(model, path):
    model = unwrap(model)
    if not hasattr(model, '_adapter_lineage'):
        model.save_pretrained(path)
        if hasattr(model, '_predictor_training_options'):
            ExactResume._json(Path(path) / 'training_options.json', model._predictor_training_options)
        return
    merged = copy.deepcopy(model).cpu()
    adapters = {}
    if getattr(model, 'timeframes', ()):
        adapters['timeframe_embedding.weight'] = merged.timeframe_embedding.weight.detach().contiguous()
    for name, layer in list(merged.named_modules()):
        if not isinstance(layer, LowRankLinear):
            continue
        adapters[f'{name}.a'] = layer.a.detach().contiguous()
        adapters[f'{name}.b'] = layer.b.detach().contiguous()
        base = layer.base
        with torch.no_grad():
            base.weight.add_((layer.b @ layer.a) * layer.scale)
        parent_name, _, leaf = name.rpartition('.')
        setattr(merged.get_submodule(parent_name), leaf, base)
    merged.save_pretrained(path)
    save_file(adapters, str(Path(path) / 'adapter.safetensors'))
    lineage = dict(model._adapter_lineage, adapter_file_sha256=file_digest(Path(path) / 'adapter.safetensors'),
                   training_state_sha256=state_digest(model), merged_state_sha256=state_digest(merged))
    ExactResume._json(Path(path) / 'adapter_lineage.json', lineage)
    if hasattr(model, '_predictor_training_options'):
        ExactResume._json(Path(path) / 'training_options.json', model._predictor_training_options)
