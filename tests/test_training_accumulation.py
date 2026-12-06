"""CPU mathematical controls for complete tokenizer microbatch ownership."""
import importlib.util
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


class MeanFixture(nn.Module):
    def __init__(self, observed_features=6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.forward_sizes = []
        self.observed_features = observed_features

    def forward(self, x):
        if self.training:
            self.forward_sizes.append(len(x))
        result = self.bias.expand_as(x).clone()
        result[..., self.observed_features:] += 100
        return (result, result), self.bias.square(), None, None

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / 'fixture.pt')


class Wrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return self.module(x)


@pytest.mark.parametrize(
    'family,observed_features,accumulation_steps',
    [(family, 6, steps) for family in ('qlib', 'csv') for steps in (1, 2, 6)]
    + [('csv', 4, 1), ('csv', 4, 2)],
)
def test_tokenizer_accumulation_includes_fifth_sample_and_matches_full_mean(
    tmp_path, monkeypatch, family, observed_features, accumulation_steps,
):
    directory = 'finetune' if family == 'qlib' else 'finetune_csv'
    filename = 'train_tokenizer.py' if family == 'qlib' else 'finetune_tokenizer.py'
    monkeypatch.syspath_prepend(str(ROOT / directory))
    spec = importlib.util.spec_from_file_location(f'{family}_accumulation_fixture', ROOT / directory / filename)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    monkeypatch.setattr(trainer.dist, 'is_initialized', lambda: False)
    monkeypatch.setattr(trainer.dist, 'all_reduce', lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer.dist, 'barrier', lambda: None)
    monkeypatch.setattr(trainer.dist, 'broadcast', lambda *args, **kwargs: None)
    values = torch.zeros(10, 4, 6)
    values[4] = values[9] = 1
    values[..., observed_features:] = 0
    train = EpochDataset(values, torch.zeros(10, 4, 5), torch.zeros(10, 4, dtype=torch.bool))
    train_loader = DataLoader(train, batch_size=5, sampler=DistributedSampler(train, num_replicas=1, rank=0, shuffle=False))
    validation_values = torch.ones(1, 4, 6)
    validation_values[..., observed_features:] = 0
    val = EpochDataset(validation_values, torch.zeros(1, 4, 5), torch.zeros(1, 4, dtype=torch.bool))
    val_loader = DataLoader(val, batch_size=1)
    from finetune.utils.exact_resume import file_digest
    for name, dataset in [('train', train), ('val', val)]:
        dataset.data_path = tmp_path / f'{name}.pt'
        torch.save(dataset.tensors, dataset.data_path)
        dataset.source_digest = file_digest(dataset.data_path)
        dataset.cohort_identity = name
        dataset.observed_feature_indices = list(range(observed_features))
    loaders = (train_loader, val_loader, train, val)
    if family == 'csv':
        loaders += (None, None)
    monkeypatch.setattr(trainer, 'create_dataloaders', lambda *args: loaders)
    config = dict(batch_size=5, accumulation_steps=accumulation_steps,
                  tokenizer_learning_rate=0., adam_weight_decay=0., adam_beta1=0.9, adam_beta2=0.95,
                  epochs=1, tokenizer_epochs=1, log_interval=100)
    fixture = MeanFixture(observed_features)
    model = Wrapper(fixture) if family == 'qlib' else fixture
    observed_gradients = []
    original_clip = torch.nn.utils.clip_grad_norm_

    def capture_gradient(parameters, max_norm):
        parameters = list(parameters)
        observed_gradients.append(fixture.bias.grad.detach().clone())
        return original_clip(parameters, max_norm)

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', capture_gradient)

    def run():
        if family == 'qlib':
            return trainer.train_model(model, torch.device('cpu'), config, str(tmp_path), None, 0, 1)
        return trainer.train_tokenizer(model, torch.device('cpu'), SimpleNamespace(**config),
                                       str(tmp_path), logging.getLogger('accumulation-fixture'))

    if accumulation_steps == 6:
        with pytest.raises(ValueError, match='actual batch size'):
            run()
        assert fixture.forward_sizes == []
        assert observed_gradients == []
        return
    result = run()
    if family == 'csv':
        assert result == pytest.approx(1.0)
    assert len(observed_gradients) == 2
    # Only sample five has a target of one: d mean((bias - target)^2)/dbias = -2/5.
    for gradient in observed_gradients:
        torch.testing.assert_close(gradient, gradient.new_tensor(-.4), rtol=1e-6, atol=1e-7)
    assert sum(fixture.forward_sizes) == 10
    if accumulation_steps == 2:
        assert fixture.forward_sizes == [2, 3, 2, 3]
    else:
        assert fixture.forward_sizes == [5, 5]
