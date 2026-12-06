"""CPU target-selection and merge algebra; no forecast or GPU-training claim."""
import json

import pytest
import torch

from finetune.utils.adapters import LowRankLinear, export_inference, inject_adapters, resolve_adapter_filters
from finetune.utils.exact_resume import state_digest
from finetune.utils.predictor_options import bind_predictor_options, bind_frozen_tokenizer
from kronos_ops.state_identity import constructor_config_digest
from model import Kronos


def predictor():
    torch.manual_seed(29)
    return Kronos(s1_bits=2, s2_bits=2, n_layers=3, d_model=16, n_heads=2, ff_dim=32,
                  ffn_dropout_p=0., attn_dropout_p=0., resid_dropout_p=0., token_dropout_p=0., learn_te=True)


def test_default_selection_retains_attention_ffn_and_dependency_targets():
    model = predictor()
    inject_adapters(model, {'adapter_rank': 2})
    selected = model._adapter_lineage['targets']
    assert any(name.startswith('dep_layer.') for name in selected)
    assert any(name.endswith('.w1') for name in selected)
    assert all(any(name.startswith(f'transformer.{index}.') for name in selected) for index in range(3))


def test_explicit_modules_and_layers_select_only_declared_weights_and_merge(tmp_path):
    model = predictor().eval()
    original = state_digest(model)
    from tests.test_core_numerics import tiny_pair
    _, tokenizer = tiny_pair(dropout=0.)
    tokenizer.eval().requires_grad_(False)
    bind_predictor_options(model, {})
    bind_frozen_tokenizer(model, tokenizer)
    inject_adapters(model, {'adapter_rank': 2, 'adapter_alpha': 4.,
                            'adapter_targets': ['v_proj', 'q_proj'], 'adapter_layers': [2]})
    lineage = model._adapter_lineage
    assert lineage['base_state_sha256'] == original
    assert lineage['target_modules'] == ['q_proj', 'v_proj']
    assert lineage['transformer_layers'] == [2]
    assert len(lineage['targets']) == 2
    assert all(name.startswith('transformer.2.') for name in lineage['targets'])
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {f'{name}.{suffix}' for name in lineage['targets'] for suffix in ('a', 'b')}
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowRankLinear):
                module.b.fill_(.02)
    first = torch.randint(0, 4, (2, 6))
    second = torch.randint(0, 4, (2, 6))
    stamps = torch.ones(2, 6, 5)
    expected = model(first, second, stamps, use_teacher_forcing=True, s1_targets=first)
    export_inference(model, tmp_path)
    merged = Kronos.from_pretrained(tmp_path, strict=True).eval()
    actual = merged(first, second, stamps, use_teacher_forcing=True, s1_targets=first)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
    stored = json.loads((tmp_path / 'adapter_lineage.json').read_text())
    assert stored['targets'] == lineage['targets']
    assert stored['merged_state_sha256'] == state_digest(merged)
    options = json.loads((tmp_path / 'training_options.json').read_text())
    assert options['checkpoint_pairing']['model_state_sha256'] == state_digest(merged)
    assert options['checkpoint_pairing']['tokenizer_state_sha256'] == state_digest(tokenizer)
    assert options['checkpoint_pairing']['model_config_sha256'] == constructor_config_digest(merged)
    assert options['checkpoint_pairing']['tokenizer_config_sha256'] == constructor_config_digest(tokenizer)
    assert options['checkpoint_pairing']['schema_version'] == 2
    assert options['initial_predictor_state_sha256'] == original


@pytest.mark.parametrize('filters', [
    {'adapter_targets': []}, {'adapter_targets': ['q_proj', 'q_proj']},
    {'adapter_targets': ['head']}, {'adapter_targets': 'q_proj'},
    {'adapter_layers': []}, {'adapter_layers': [True]}, {'adapter_layers': [-1]},
    {'adapter_layers': [0, 0]}, {'adapter_layers': [9]},
])
def test_invalid_filters_do_not_freeze_or_mutate_model(filters):
    model = predictor()
    original = state_digest(model)
    with pytest.raises(ValueError, match='adapter_'):
        inject_adapters(model, {'adapter_rank': 2, **filters})
    assert state_digest(model) == original
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert not hasattr(model, '_adapter_lineage')


def test_filters_without_adapters_are_not_silently_ignored():
    with pytest.raises(ValueError, match='adapter_rank > 0'):
        inject_adapters(predictor(), {'adapter_rank': 0, 'adapter_targets': ['q_proj']})
