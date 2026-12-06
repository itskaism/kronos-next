"""CPU objective/ownership controls; actual training acceptance requires CUDA."""
import importlib.util
import math
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class EpochDataset(TensorDataset):
    def __init__(self, *tensors):
        super().__init__(*tensors)
        self.observed_feature_indices = list(range(tensors[0].shape[-1]))

    def set_epoch_seed(self, epoch):
        pass


class Wrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class ReconstructionFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        prediction = self.bias.expand_as(x)
        # An intentionally large context-wide auxiliary must not enter validation.
        return (prediction, prediction), (self.bias - 100).square(), None, None

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / 'fixture.pt')


class PredictorFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self._hub_mixin_config = {}
        from model.module import DualHead
        self.logits = nn.Parameter(torch.arange(4, dtype=torch.float32))
        self.head = DualHead(2, 2, 4)
        self.attention_masks = []
        self.conditioning = []

    def forward(self, first, second, stamps, padding_mask=None, use_teacher_forcing=False, s1_targets=None):
        self.attention_masks.append(padding_mask)
        self.conditioning.append((use_teacher_forcing, s1_targets))
        logits = self.logits.expand(*first.shape, 4)
        return logits, logits

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / 'fixture.pt')


class EncoderFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self._hub_mixin_config = {}

    def encode(self, x, half):
        ids = x[:, :, 0].long()
        return ids, ids


@pytest.mark.parametrize('kind', ['tokenizer', 'predictor'])
@pytest.mark.parametrize(
    'family,ownership,val_batch_size',
    [
        ('qlib', 'owned', 1), ('qlib', 'owned', 2),
        ('qlib', 'zero', 1), ('qlib', 'zero', 2),
        ('qlib', 'remote', 1), ('qlib', 'remote', 2),
        ('qlib', 'empty', 1),
        ('csv', 'owned', 1), ('csv', 'owned', 2),
        ('csv', 'zero', 1), ('csv', 'zero', 2),
        ('csv', 'empty', 1),
    ],
)
def test_validation_scores_only_owned_targets_and_keeps_attention_context(
    tmp_path, monkeypatch, kind, ownership, val_batch_size, family,
):
    directory = 'finetune' if family == 'qlib' else 'finetune_csv'
    filename = f'train_{kind}.py' if family == 'qlib' else (
        'finetune_base_model.py' if kind == 'predictor' else 'finetune_tokenizer.py'
    )
    monkeypatch.syspath_prepend(str(ROOT / directory))
    spec = importlib.util.spec_from_file_location(f'{family}_{kind}_objective', ROOT / directory / filename)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    remote_totals = iter([8., 2.])

    def reduce_fixture(tensor, **kwargs):
        if ownership == 'remote':
            tensor.fill_(next(remote_totals))

    monkeypatch.setattr(trainer.dist, 'all_reduce', reduce_fixture)
    monkeypatch.setattr(trainer.dist, 'barrier', lambda: None)
    monkeypatch.setattr(trainer.dist, 'broadcast', lambda *args, **kwargs: None)
    if family == 'csv':
        monkeypatch.setattr(trainer.dist, 'is_initialized', lambda: False)
    train = EpochDataset(torch.ones(2, 5, 6), torch.zeros(2, 5, 5), torch.zeros(2, 5, dtype=torch.bool))
    train_loader = DataLoader(train, batch_size=1, sampler=DistributedSampler(train, num_replicas=1, rank=0))
    values = torch.ones(3, 5, 6)
    values[:, :4] = 100 if kind == 'tokenizer' else 3
    if kind == 'predictor':
        values[:, -1] = 0
    exclude = torch.tensor([[True, True, True, True, False]]).expand(3, -1).clone()
    # The second row is a distributed padding replica, entirely unowned.
    exclude[1] = True
    values[1] = 50 if kind == 'tokenizer' else 3
    # Unequal owned-target counts: one target in row 0, three in row 2.
    values[2] = 3
    exclude[2, 2:] = False
    if ownership in {'zero', 'remote'}:
        exclude[:] = True
    if ownership == 'empty':
        values, exclude = values[:0], exclude[:0]
    val = EpochDataset(values, torch.zeros(len(values), 5, 5), exclude)
    from finetune.utils.exact_resume import file_digest
    for name, dataset in [('train', train), ('val', val)]:
        dataset.data_path = tmp_path / f'{name}.pt'
        torch.save(dataset.tensors, dataset.data_path)
        dataset.source_digest = file_digest(dataset.data_path)
        dataset.cohort_identity = name
    val_loader = DataLoader(val, batch_size=val_batch_size)
    loaders = (train_loader, val_loader, train, val)
    if family == 'csv':
        loaders += (None, None)
    monkeypatch.setattr(trainer, 'create_dataloaders', lambda *args: loaders)
    config = dict(batch_size=1, accumulation_steps=1, tokenizer_learning_rate=0.,
                  predictor_learning_rate=0., adam_weight_decay=0., adam_beta1=.9,
                  adam_beta2=.95, epochs=1, tokenizer_epochs=1, basemodel_epochs=1, log_interval=100)
    fixture = ReconstructionFixture() if kind == 'tokenizer' else PredictorFixture()
    model = Wrapper(fixture) if family == 'qlib' else fixture
    def run():
        if family == 'csv':
            settings = SimpleNamespace(**config)
            logger = logging.getLogger('csv-objective-fixture')
            if kind == 'tokenizer':
                value = trainer.train_tokenizer(model, torch.device('cpu'), settings, str(tmp_path), logger)
            else:
                value = trainer.train_model(model, EncoderFixture(), torch.device('cpu'), settings, str(tmp_path), logger)
            return {'best_val_loss': value}
        if kind == 'tokenizer':
            return trainer.train_model(model, torch.device('cpu'), config, str(tmp_path), None, 0, 1)[1]
        return trainer.train_model(model, EncoderFixture(), torch.device('cpu'), config, str(tmp_path), None, 0, 1)

    if ownership in {'zero', 'empty'}:
        with pytest.raises(ValueError, match='no owned targets'):
            run()
        assert not (tmp_path / 'checkpoints' / 'best_model').exists()
        assert not (tmp_path / 'best_model').exists()
        return
    result = run()
    if ownership == 'remote':
        expected = 4.0
    elif kind == 'tokenizer':
        expected = (1. + 3 * 9.) / 4
    else:
        ce_zero = torch.logsumexp(torch.arange(4, dtype=torch.float32), dim=0).item()
        expected = (ce_zero + 3 * (ce_zero - 3)) / 4
    if kind == 'predictor':
        assert len(fixture.attention_masks) == 2 + math.ceil(3 / val_batch_size)
        assert all(mask is None for mask in fixture.attention_masks)
        assert all(not forced for forced, _ in fixture.conditioning[:2])
        assert all(forced and targets is not None for forced, targets in fixture.conditioning[2:])
    assert math.isfinite(result['best_val_loss'])
    assert result['best_val_loss'] == pytest.approx(expected)
