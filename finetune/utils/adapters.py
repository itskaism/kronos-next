"""Optional predictor LoRA, with explicit frozen-base lineage and merged exports."""
import copy
import math
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file
from .exact_resume import ExactResume, file_digest, state_digest, unwrap

ADAPTER_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'w1', 'w2', 'w3')


def resolve_adapter_filters(config):
    """Validate explicit leaf-module and zero-based transformer-block filters."""
    cfg = config if isinstance(config, dict) else vars(config)
    names, layers = cfg.get('adapter_targets'), cfg.get('adapter_layers')
    if names is not None:
        if (not isinstance(names, (list, tuple)) or not names
                or any(type(name) is not str or name not in ADAPTER_TARGETS for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(f'adapter_targets must be distinct supported module names: {ADAPTER_TARGETS}')
        names = sorted(names)
    if layers is not None:
        if (not isinstance(layers, (list, tuple)) or not layers
                or any(type(index) is not int or index < 0 for index in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError('adapter_layers must be distinct nonnegative transformer block indices')
        layers = sorted(layers)
    return names, layers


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
    target_names, selected_layers = resolve_adapter_filters(cfg)
    if not rank:
        if target_names is not None or selected_layers is not None:
            raise ValueError('adapter_targets and adapter_layers require adapter_rank > 0')
        return model
    alpha = cfg.get('adapter_alpha', float(rank))
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('adapter_alpha must be finite and positive')
    if hasattr(model, '_adapter_lineage'):
        raise ValueError('Adapters already injected')
    if selected_layers is not None:
        depth = len(getattr(model, 'transformer', ()))
        if any(index >= depth for index in selected_layers):
            raise ValueError('adapter_layers contains an index outside the predictor transformer')
    names = set(ADAPTER_TARGETS if target_names is None else target_names)

    def selected(name):
        if selected_layers is None:
            return True
        parts = name.split('.')
        return len(parts) > 2 and parts[0] == 'transformer' and parts[1].isdigit() and int(parts[1]) in selected_layers

    targets = [(name, layer) for name, layer in model.named_modules()
               if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in names and selected(name)]
    if not targets:
        raise ValueError('Predictor has no supported adapter targets')
    found = {name.rsplit('.', 1)[-1] for name, _ in targets}
    if target_names is not None and found != names:
        raise ValueError(f'Requested adapter_targets did not match selected layers: {sorted(names - found)}')
    if any(rank > min(layer.in_features, layer.out_features) for _, layer in targets):
        raise ValueError('adapter_rank exceeds a target dimension')
    lineage = {'schema': 1, 'kind': 'lora', 'base_state_sha256': state_digest(model), 'rank': rank, 'alpha': alpha,
               'targets': [name for name, _ in targets], 'target_modules': target_names,
               'transformer_layers': selected_layers}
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
            _export_training_options(model, model, path)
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
        _export_training_options(model, merged, path)


def _export_training_options(training_model, exported_model, path):
    from kronos_ops.state_identity import constructor_config_digest
    options = dict(training_model._predictor_training_options)
    if options.get('tokenizer_state_sha256'):
        if not options.get('tokenizer_config_sha256'):
            raise ValueError('Export requires binding the frozen tokenizer constructor configuration')
        options['checkpoint_pairing'] = {
            'schema_version': 2, 'digest_algorithm': 'named_tensors_sha256_v1',
            'model_state_sha256': state_digest(exported_model),
            'tokenizer_state_sha256': options['tokenizer_state_sha256'],
            'config_digest_algorithm': 'constructor_config_sha256_v1',
            'model_config_sha256': constructor_config_digest(exported_model),
            'tokenizer_config_sha256': options['tokenizer_config_sha256'],
        }
    if hasattr(training_model, '_adapter_lineage'):
        options['adapter_lineage'] = dict(training_model._adapter_lineage)
    ExactResume._json(Path(path) / 'training_options.json', options)
