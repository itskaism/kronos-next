"""CPU/Gloo mathematical reducer controls, not evidence of CUDA training acceptance."""
import logging
import copy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_training_multitimeframe import unified


def _serial_gloo_backend(store, rank, world_size, timeout):
    options = dist.ProcessGroupGloo._Options()
    options._devices = [dist.ProcessGroupGloo.create_default_device()]
    options._timeout = timeout
    options._threads = 1
    backend = dist.ProcessGroupGloo(store, rank, world_size, options)
    backend._set_sequence_number_for_group()
    return backend


def init_gloo_control(rendezvous, rank, **kwargs):
    # One work queue releases tensor work before the final tensor-free barrier.
    # PyTorch 2.13 ignores pg_options in its built-in Gloo constructor.
    name = 'gloo_serial_control'
    if name not in dist.Backend.backend_list:
        dist.Backend.register_backend(name, _serial_gloo_backend, devices=['cpu'])
    dist.init_process_group(name, init_method=rendezvous, rank=rank, world_size=2, **kwargs)


class EpochDataset(TensorDataset):
    def __init__(self, *tensors):
        super().__init__(*tensors)
        self.observed_feature_indices = list(range(tensors[0].shape[-1]))

    def set_epoch_seed(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        padding = False
        if isinstance(index, tuple):
            index, padding = index
        x, stamps, exclude = super().__getitem__(index)
        return x, stamps, torch.ones_like(exclude) if padding else exclude


class FixtureHead:
    @staticmethod
    def compute_loss(first, second, target_first, target_second, padding_mask=None):
        if padding_mask is not None:
            first, second = first[~padding_mask], second[~padding_mask]
            target_first, target_second = target_first[~padding_mask], target_second[~padding_mask]
        a = nn.functional.cross_entropy(first.reshape(-1, 8), target_first.flatten())
        b = nn.functional.cross_entropy(second.reshape(-1, 8), target_second.flatten())
        return (a + b) / 2, a, b


class FixturePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        # The fixture has a fixed, no-argument constructor configuration.
        self._hub_mixin_config = {}
        self.embedding = nn.Embedding(8, 4)
        self.projection = nn.Linear(4, 8)
        self.head = FixtureHead()

    def forward(self, first, second, stamps, use_teacher_forcing=False, s1_targets=None):
        logits = self.projection(self.embedding(first) + self.embedding(second))
        if use_teacher_forcing:
            assert s1_targets is not None and s1_targets.shape == first.shape
            assert s1_targets.dtype == first.dtype
            assert torch.equal(s1_targets[:, :-1], first[:, 1:])
            # Make the diagnostic genuinely depend on the supplied true S1;
            # simply accepting unused kwargs would not test its objective.
            conditional = self.projection(self.embedding(first) + self.embedding(s1_targets))
            return logits, conditional
        assert s1_targets is None
        return logits, logits

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / 'fixture.pt')


class FixtureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self._hub_mixin_config = {}

    def encode(self, x, half):
        return x[:, :, 0].long() % 8, x[:, :, 1].long() % 8


def test_predictor_fixture_exercises_true_s1_validation_objective():
    model = FixturePredictor().eval()
    first = torch.tensor([[0, 1, 2], [3, 4, 5]])
    second = torch.zeros_like(first)
    targets = torch.tensor([[1, 2, 3], [4, 5, 6]])
    ordinary = model(first, second, None)
    forced = model(first, second, None, use_teacher_forcing=True, s1_targets=targets)
    assert torch.equal(ordinary[0], forced[0])
    assert not torch.equal(ordinary[1], forced[1])
    expected = model.projection(model.embedding(first) + model.embedding(targets))
    assert torch.equal(forced[1], expected)
    with pytest.raises(AssertionError):
        model(first, second, None, use_teacher_forcing=True, s1_targets=first)


def test_predictor_fixture_binds_explicit_constructor_configuration():
    from finetune.utils.predictor_options import bind_frozen_tokenizer, bind_predictor_options
    from kronos_ops.state_identity import constructor_config_digest
    model, tokenizer = FixturePredictor(), FixtureEncoder().eval()
    bind_predictor_options(model, {})
    bind_frozen_tokenizer(model, tokenizer)
    assert model._predictor_training_options['tokenizer_config_sha256'] == constructor_config_digest(tokenizer)
    assert model._predictor_training_options['initial_predictor_config_sha256'] == constructor_config_digest(model)


class FixtureTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2, 2)

    def forward(self, x):
        z = self.projection(x)
        return (z, z + 0.1), self.projection.weight.square().mean(), None, None

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / 'fixture.pt')


def _run_rank(rank, rendezvous, output_dir, kind, val_size, target_mask_scenario=None):
    device = torch.device('cpu')
    init_gloo_control(rendezvous, rank)
    try:
        from finetune_csv import finetune_base_model, finetune_tokenizer
        module = finetune_base_model if kind == 'predictor' else finetune_tokenizer
        torch.manual_seed(123)
        x = (torch.arange(32, device=device).reshape(4, 4, 2).float() + rank * 3) % 8
        from finetune.utils.training_utils import ValidationSampler
        exclude = torch.zeros(4, 4, dtype=torch.bool)
        if target_mask_scenario is not None:
            assert kind == 'predictor'
            assert target_mask_scenario in {'unequal', 'padding_only_rank'}
            if rank == 1:
                if target_mask_scenario == 'unequal':
                    exclude[:, 1:3] = True
                else:
                    exclude[:] = True
        dataset = EpochDataset(x, torch.zeros(4, 4, 5), exclude)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        val_x = (torch.arange(val_size * 8, device=device).reshape(val_size, 4, 2).float() * .7) % 8
        val_dataset = EpochDataset(val_x, torch.zeros(val_size, 4, 5), torch.zeros(val_size, 4, dtype=torch.bool))
        from finetune.utils.exact_resume import file_digest
        for name, item in [('train', dataset), ('val', val_dataset)]:
            item.data_path = Path(output_dir).parent / f'{name}.input'
            item.source_digest = file_digest(item.data_path)
            item.cohort_identity = name
        val_loader = DataLoader(val_dataset, batch_size=1, sampler=ValidationSampler(val_dataset, 2, rank))
        module.create_dataloaders = lambda config: (loader, val_loader, dataset, val_dataset, None, None)
        calls = []

        def wrap(model, **kwargs):
            wrapped = DistributedDataParallel(model)
            wrapped.register_forward_pre_hook(lambda wrapper, args: calls.append(wrapper.training))
            return wrapped

        module.DDP = wrap
        config = SimpleNamespace(predictor_learning_rate=0.01, tokenizer_learning_rate=0.01,
                                 adam_beta1=0.9, adam_beta2=0.95, adam_weight_decay=0.0,
                                 basemodel_epochs=1, tokenizer_epochs=1,
                                 accumulation_steps=1, log_interval=100)
        model = FixturePredictor() if kind == 'predictor' else FixtureTokenizer()
        model.to(device)
        before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
        reference = copy.deepcopy(model)
        shards = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(shards, x)
        mask_shards = [torch.empty_like(exclude) for _ in range(2)]
        dist.all_gather(mask_shards, exclude)
        betas = (.9, .95) if kind == 'predictor' else (.9, .999)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=.01, betas=betas, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=.01, steps_per_epoch=2, epochs=1, pct_start=.03, div_factor=10,
        )
        expected_gradients = []
        incorrect_gradients = []
        original_clip = torch.nn.utils.clip_grad_norm_
        for step in range(2):
            global_x = torch.cat([shard[step * 2:(step + 1) * 2] for shard in shards])
            global_exclude = torch.cat([mask[step * 2:(step + 1) * 2] for mask in mask_shards])
            optimizer.zero_grad()
            if kind == 'predictor':
                first, second = FixtureEncoder().encode(global_x, half=True)
                logits = reference(first[:, :-1], second[:, :-1], None)
                objective = reference.head.compute_loss(
                    *logits, first[:, 1:], second[:, 1:], padding_mask=global_exclude[:, 1:])[0]
                if target_mask_scenario is not None:
                    rank_means = []
                    valid_counts = []
                    for shard, mask in zip(shards, mask_shards):
                        local_x = shard[step * 2:(step + 1) * 2]
                        local_exclude = mask[step * 2:(step + 1) * 2, 1:]
                        local_first, local_second = FixtureEncoder().encode(local_x, half=True)
                        local_logits = reference(local_first[:, :-1], local_second[:, :-1], None)
                        valid_counts.append(int((~local_exclude).sum()))
                        if valid_counts[-1]:
                            rank_mean = reference.head.compute_loss(
                                *local_logits, local_first[:, 1:], local_second[:, 1:],
                                padding_mask=local_exclude)[0]
                        else:
                            rank_mean = (local_logits[0].sum() + local_logits[1].sum()) * 0.0
                        rank_means.append(rank_mean)
                    assert valid_counts == ([6, 2] if target_mask_scenario == 'unequal' else [6, 0])
                    # Negative control: DDP's average of unweighted rank-local means
                    # is not the global target mean when ranks own unequal evidence.
                    incorrect = torch.autograd.grad(sum(rank_means) / 2, tuple(reference.parameters()))
                    incorrect_gradients.append(torch.cat([gradient.detach().flatten() for gradient in incorrect]))
            else:
                (pre, reconstruction), auxiliary, _, _ = reference(global_x)
                objective = (nn.functional.mse_loss(pre, global_x) +
                             nn.functional.mse_loss(reconstruction, global_x) + auxiliary) / 2
            objective.backward()
            expected_gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in reference.parameters()]))
            original_clip(reference.parameters(), 3.0 if kind == 'predictor' else 2.0)
            optimizer.step()
            scheduler.step()
        observed_gradients = []

        def record_clip(parameters, max_norm):
            parameters = list(parameters)
            observed_gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in parameters]))
            return original_clip(parameters, max_norm)

        torch.nn.utils.clip_grad_norm_ = record_clip
        logger = logging.getLogger(f'ddp-fixture-{rank}')
        if kind == 'predictor':
            loss = module.train_model(model, FixtureEncoder(), device, config, output_dir, logger)
        else:
            loss = module.train_tokenizer(model, device, config, output_dir, logger)
        torch.nn.utils.clip_grad_norm_ = original_clip
        assert calls == [True, True] + [False] * ((val_size + 1) // 2)
        for observed, expected in zip(observed_gradients, expected_gradients):
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
        assert len(observed_gradients) == len(expected_gradients) == 2
        if target_mask_scenario is not None:
            assert len(incorrect_gradients) == len(expected_gradients)
            for observed, expected, incorrect in zip(observed_gradients, expected_gradients, incorrect_gradients):
                assert not torch.allclose(expected, incorrect, rtol=1e-5, atol=1e-6)
                assert not torch.allclose(observed, incorrect, rtol=1e-5, atol=1e-6)
        with torch.no_grad():
            if kind == 'predictor':
                first, second = FixtureEncoder().encode(val_x, half=True)
                logits = model(first[:, :-1], second[:, :-1], None,
                               use_teacher_forcing=True, s1_targets=first[:, 1:])
                expected_val = model.head.compute_loss(*logits, first[:, 1:], second[:, 1:])[0]
            else:
                (_, reconstruction), _, _, _ = model(val_x)
                expected_val = nn.functional.mse_loss(reconstruction, val_x)
        assert loss == pytest.approx(expected_val.item(), rel=1e-6)
        assert torch.isfinite(torch.tensor(loss))
        after = torch.cat([p.detach().flatten() for p in model.parameters()])
        assert not torch.equal(before, after)
        gathered = [torch.empty_like(after) for _ in range(2)]
        dist.all_gather(gathered, after)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        reference_weights = torch.cat([p.detach().flatten() for p in reference.parameters()])
        torch.testing.assert_close(after, reference_weights, rtol=1e-5, atol=1e-6)
        # Drain tensor collectives on both ranks before Gloo worker teardown.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('kind', ['predictor', 'tokenizer'])
@pytest.mark.parametrize('val_size', [1, 3])
def test_csv_train_and_validation_use_real_ddp_wrapper(tmp_path, kind, val_size):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Gloo is required for the CPU mathematical DDP control')
    for name in ('train', 'val'):
        (tmp_path / f'{name}.input').write_text(f'{kind}:{name}:{val_size}')
    rendezvous = (tmp_path / 'rendezvous').as_uri()
    mp.spawn(_run_rank, args=(rendezvous, str(tmp_path / 'output'), kind, val_size), nprocs=2, join=True)


@pytest.mark.parametrize('target_mask_scenario', ['unequal', 'padding_only_rank'])
def test_predictor_ddp_gradients_weight_actual_targets(tmp_path, target_mask_scenario):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Gloo is required for the CPU mathematical DDP control')
    for name in ('train', 'val'):
        (tmp_path / f'{name}.input').write_text(f'predictor:{name}:{target_mask_scenario}')
    rendezvous = (tmp_path / 'rendezvous').as_uri()
    # join=True requires both actual worker processes to exit successfully.
    mp.spawn(_run_rank, args=(rendezvous, str(tmp_path / 'output'), 'predictor', 3, target_mask_scenario),
             nprocs=2, join=True)


def _resume_rank(rank, rendezvous, root, scenario):
    import json
    from finetune.utils.exact_resume import ExactResume, file_digest
    root = Path(root)
    init_gloo_control(rendezvous, rank)
    try:
        dataset = EpochDataset(torch.ones(4, 2))
        dataset.data_path = root / 'source.input'
        dataset.source_digest = file_digest(dataset.data_path)
        dataset.cohort_identity = 'shared-fixed-cohort'

        def components():
            torch.manual_seed(77)
            model = nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.01, total_steps=4)
            return model, optimizer, scheduler

        model, optimizer, scheduler = components()
        config = {'checkpoint_interval': 1, 'epochs': 2}
        recovery = ExactResume(model, optimizer, scheduler, config, [dataset], root / 'run',
                               steps_per_epoch=2, rank=rank, world_size=2)
        checkpoints = []
        for step in (1, 2):
            optimizer.zero_grad()
            model(torch.ones(2, 2)).square().mean().backward()
            optimizer.step()
            scheduler.step()
            recovery.boundary(0, step, step, float('inf'))
            checkpoints.append(recovery.root / json.loads((recovery.root / 'latest.json').read_text())['checkpoint'])
        selected = checkpoints[0]
        if scenario == 'mixed' and rank == 1:
            selected = checkpoints[1]
        elif scenario == 'missing' and rank == 1:
            selected = root / 'missing-checkpoint'
        elif scenario == 'cursor':
            if rank == 0:
                payload = torch.load(checkpoints[1] / 'rank-1.pt', weights_only=True)
                torch.save(payload, checkpoints[0] / 'rank-1.pt')
                manifest_path = checkpoints[0] / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                manifest['ranks'][1] = file_digest(checkpoints[0] / 'rank-1.pt')
                manifest_path.write_text(json.dumps(manifest))
            dist.barrier()
        model, optimizer, scheduler = components()
        before = copy.deepcopy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
        error = None
        try:
            loaded = ExactResume(model, optimizer, scheduler, dict(config, resume_from=str(selected)),
                                 [dataset], root / 'relocated', steps_per_epoch=2, rank=rank, world_size=2)
        except (ValueError, FileNotFoundError) as exc:
            error = str(exc)
        if scenario == 'same':
            assert error is None and (loaded.epoch, loaded.batch, loaded.step) == (0, 1, 1)
            assert scheduler.last_epoch == 1
        else:
            assert error is not None
            if scenario in ('mixed', 'cursor'):
                assert 'agreement mismatch' in error
            for name, value in model.state_dict().items():
                assert torch.equal(value, before[0][name]), 'Rejected resume mutated model'
            assert optimizer.state_dict() == before[1], 'Rejected resume mutated optimizer'
            assert scheduler.state_dict() == before[2], 'Rejected resume mutated scheduler'
        (root / f'rank-{rank}.json').write_text(json.dumps({'scenario': scenario, 'rejected': error is not None}))
        # Rejected recovery still has completed tensor collectives to drain.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('scenario', ['same', 'mixed', 'missing', 'cursor'])
def test_distributed_resume_agrees_before_applying_any_state(tmp_path, scenario):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Gloo is required for the distributed recovery control')
    (tmp_path / 'source.input').write_bytes(b'immutable common input')
    mp.spawn(_resume_rank, args=((tmp_path / 'resume-rendezvous').as_uri(), str(tmp_path), scenario),
             nprocs=2, join=True)


def _forecast_selection_rank(rank, rendezvous, root, config):
    import datetime
    import json
    from finetune_csv.forecast_validation import ForecastSelection, rank_zero_call
    from tests.test_core_numerics import tiny_pair
    from tests.test_training_resume import seed
    init_gloo_control(rendezvous, rank, timeout=datetime.timedelta(seconds=120))
    try:
        seed()
        model, tokenizer = tiny_pair(dropout=0.1)
        model.configure_timeframes(config.multitimeframe_manifest['timeframes'])
        selection = ForecastSelection(config, model, tokenizer, torch.device('cpu'), root)
        assert not selection.evaluate(model, tokenizer, epoch=0, step=0)
        assert not selection.evaluate(model, tokenizer, epoch=1, step=9)
        assert selection.report['stopped_early']
        reports = [None, None]
        dist.all_gather_object(reports, selection.report)
        assert reports[0] == reports[1]
        def fail_on_owner():
            raise RuntimeError('deliberate rank-zero forecast failure')
        with pytest.raises(ValueError, match='deliberate rank-zero forecast failure'):
            rank_zero_call(fail_on_owner)
        # Both ranks must still reach another collective after the failure.
        dist.barrier()
        if rank == 0:
            assert json.loads((Path(root) / 'selection.json').read_text()) == selection.report
    finally:
        dist.destroy_process_group()


def test_real_forecast_selection_and_failures_agree_across_ranks(unified, tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Gloo is required for synchronized forecast decisions')
    *_, config = unified
    config.max_validation_regression = 0.05
    config.early_stopping_min_delta = 0.0
    config.early_stopping_patience = 1
    mp.spawn(_forecast_selection_rank,
             args=((tmp_path / 'forecast-rendezvous').as_uri(), str(tmp_path / 'forecast-report'), config),
             nprocs=2, join=True)
