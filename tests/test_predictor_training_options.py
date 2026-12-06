"""Real tiny-model objective controls; no pretrained weights or training claims."""
import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from finetune.utils.adapters import export_inference
from finetune.utils.exact_resume import ExactResume, file_digest
from finetune.utils.predictor_options import bind_predictor_options, bind_frozen_tokenizer, predictor_forward, resolve_s1_conditioning
from finetune.utils.predictor_options import encode_frozen, predictor_autocast, resolve_predictor_precision, validate_predictor_precision
from kronos_ops.state_identity import constructor_config_digest, state_digest
from tests.test_core_numerics import tiny_pair


@pytest.mark.parametrize('value', [None, '', 'scheduled', True, 1, ['sampled']])
def test_invalid_policy_fails_before_training(value):
    with pytest.raises(ValueError, match='s1_conditioning'):
        resolve_s1_conditioning({'s1_conditioning': value})


def inputs(model):
    first = torch.randint(0, 2 ** model.s1_bits, (2, 5))
    second = torch.randint(0, 2 ** model.s2_bits, (2, 5))
    return first[:, :-1], second[:, :-1], torch.ones(2, 4, 5), first[:, 1:]


def test_sampled_default_preserves_legacy_forward_and_rng():
    model, _ = tiny_pair(dropout=0.)
    model.eval()
    data = inputs(model)
    config = {}
    policy = bind_predictor_options(model, config)
    assert policy == config['s1_conditioning'] == 'sampled'
    state = torch.get_rng_state()
    expected = model(*data[:3])
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(state)
    actual = predictor_forward(model, *data, policy=policy)
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_teacher_forced_matches_chain_likelihood_without_sampling(monkeypatch):
    model, _ = tiny_pair(dropout=0.)
    model.eval()
    data = inputs(model)
    expected = model(*data[:3], use_teacher_forcing=True, s1_targets=data[3])
    def unexpected_sample(*args, **kwargs):
        raise AssertionError('Teacher-forced objective must not sample S1')
    monkeypatch.setattr(torch, 'multinomial', unexpected_sample)
    state = torch.get_rng_state()
    actual = predictor_forward(model, *data, policy='teacher_forced')
    assert torch.equal(state, torch.get_rng_state())
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)
    loss = model.head.compute_loss(*actual, data[3], torch.zeros_like(data[3]))[0]
    loss.backward()
    assert model.embedding.emb_s1.weight.grad is not None
    assert torch.isfinite(loss)


def make_recovery(tmp_path, policy, resume=None):
    torch.manual_seed(42)
    model, tokenizer = tiny_pair(dropout=0.)
    config = SimpleNamespace(s1_conditioning=policy, resume_from=str(resume) if resume else None)
    bind_predictor_options(model, config)
    tokenizer.eval().requires_grad_(False)
    bind_frozen_tokenizer(model, tokenizer)
    source = tmp_path / 'source.bin'
    source.write_bytes(b'fixed-window-fixture')
    class Dataset:
        data_path = source
        source_digest = file_digest(source)
        cohort_identity = 'owned-fixed-windows'
        def __len__(self):
            return 2
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=4)
    recovery = ExactResume(model, optimizer, scheduler, config, [Dataset()], tmp_path / 'run',
                           steps_per_epoch=2, tokenizer=tokenizer, training_stage='predictor')
    return model, recovery


def test_objective_is_bound_to_resume_and_export(tmp_path):
    model, recovery = make_recovery(tmp_path, 'sampled')
    recovery.save()
    assert recovery.identity['predictor_training_options']['s1_conditioning'] == 'sampled'
    _, same = make_recovery(tmp_path, 'sampled', recovery.root)
    assert same.identity_hash == recovery.identity_hash
    with pytest.raises(ValueError, match='identity mismatch'):
        make_recovery(tmp_path, 'teacher_forced', recovery.root)
    export_inference(model, tmp_path / 'export')
    options = json.loads((tmp_path / 'export' / 'training_options.json').read_text())
    assert all(options[key] == value for key, value in model._predictor_training_options.items())
    assert options['validation_s1_conditioning'] == 'teacher_forced'
    assert options['predictor_precision'] == 'fp32'
    assert options['tokenizer_precision'] == options['validation_precision'] == 'fp32'
    assert options['checkpoint_pairing']['tokenizer_state_sha256'] == options['tokenizer_state_sha256']
    assert options['checkpoint_pairing']['digest_algorithm'] == 'named_tensors_sha256_v1'
    assert options['checkpoint_pairing']['schema_version'] == 2
    assert options['checkpoint_pairing']['model_config_sha256'] == constructor_config_digest(model)
    assert options['checkpoint_pairing']['tokenizer_config_sha256'] == options['tokenizer_config_sha256']
    assert options['checkpoint_pairing']['config_digest_algorithm'] == 'constructor_config_sha256_v1'


def test_pairing_binds_configuration_when_weight_shapes_and_values_match():
    model, tokenizer = tiny_pair(dropout=0.)
    other_model = type(model)(**dict(model._hub_mixin_config, token_dropout_p=.1))
    other_tokenizer = type(tokenizer)(**dict(tokenizer._hub_mixin_config, ffn_dropout_p=.1))
    other_model.load_state_dict(model.state_dict())
    other_tokenizer.load_state_dict(tokenizer.state_dict())
    assert state_digest(model) == state_digest(other_model)
    assert state_digest(tokenizer) == state_digest(other_tokenizer)
    for predictor, encoder in ((model, tokenizer), (other_model, other_tokenizer)):
        bind_predictor_options(predictor, {})
        bind_frozen_tokenizer(predictor, encoder.eval().requires_grad_(False))
    options, other = model._predictor_training_options, other_model._predictor_training_options
    assert options['initial_predictor_state_sha256'] == other['initial_predictor_state_sha256']
    assert options['tokenizer_state_sha256'] == other['tokenizer_state_sha256']
    assert options['initial_predictor_config_sha256'] != other['initial_predictor_config_sha256']
    assert options['tokenizer_config_sha256'] != other['tokenizer_config_sha256']


@pytest.mark.parametrize('value', ['fp16', 'auto', None, True, 16])
def test_unsupported_precision_is_rejected(value):
    with pytest.raises(ValueError, match='predictor_precision'):
        resolve_predictor_precision({'predictor_precision': value})


def test_bf16_has_no_cpu_fallback():
    with pytest.raises(RuntimeError, match='native BF16'):
        validate_predictor_precision('bf16', 'cpu')


def test_bf16_rejects_emulation_and_checks_selected_device(monkeypatch):
    observed = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda device: observed.append(str(device)) or nullcontext())
    def unsupported(*, including_emulation):
        assert including_emulation is False
        return False
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', unsupported)
    with pytest.raises(RuntimeError, match='selected CUDA device'):
        validate_predictor_precision('bf16', 'cuda:2')
    assert observed == ['cuda:2']


def test_parameter_dtype_cannot_silently_change_optimizer_precision():
    model, _ = tiny_pair(dropout=0.)
    model.half()
    with pytest.raises(ValueError, match='FP32 parameters'):
        bind_predictor_options(model, {})


def test_frozen_encoding_disables_ambient_autocast_and_preserves_tokens():
    _, tokenizer = tiny_pair(dropout=0.)
    tokenizer.eval().requires_grad_(False)
    values = torch.randn(2, 5, 6)
    expected = encode_frozen(tokenizer, values)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = encode_frozen(tokenizer, values)
        with predictor_autocast('cpu', 'fp32'):
            assert not torch.is_autocast_enabled('cpu')
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires actual native BF16 CUDA hardware')
def test_native_bf16_predictor_step_keeps_tokenizer_and_optimizer_fp32():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip('Selected CUDA device has no native BF16')
    model, tokenizer = tiny_pair(dropout=0., device='cuda')
    tokenizer.eval().requires_grad_(False)
    bind_predictor_options(model, {'predictor_precision': 'bf16'})
    values = torch.randn(2, 5, 6, device='cuda')
    first, second = encode_frozen(tokenizer, values)
    stamps = torch.ones(2, 4, 5, device='cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    with predictor_autocast('cuda', 'bf16'):
        logits = predictor_forward(model, first[:, :-1], second[:, :-1], stamps,
                                   first[:, 1:], policy='teacher_forced')
        assert logits[0].dtype == torch.bfloat16
        loss = model.head.compute_loss(*logits, first[:, 1:], second[:, 1:])[0]
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(parameter.dtype == torch.float32 for parameter in tokenizer.parameters())
    assert all(parameter.grad is None for parameter in tokenizer.parameters())
    assert all(state['exp_avg'].dtype == torch.float32 for state in optimizer.state.values())
