from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from finetune.qlib_frames import save_frames

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finetune_csv.finetune_base_model import CustomKlineDataset
from finetune_csv.config_loader import training_device
from finetune.utils.training_utils import ValidationSampler, masked_reconstruction_loss


@pytest.mark.parametrize('n_windows', [1, 9972, 9973, 9974])
def test_csv_window_indices_are_bijective(tmp_path, n_windows):
    rows = n_windows + 3  # lookback 2 + prediction 1 + next-token row
    frame = pd.DataFrame({'timestamps': pd.date_range('2024-01-01', periods=rows, freq='min')})
    for column in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        frame[column] = np.arange(rows, dtype=float) + 1
    path = tmp_path / 'bars.csv'
    frame.to_csv(path, index=False)
    dataset = CustomKlineDataset(path, lookback_window=2, predict_window=1,
                                 train_ratio=1.0, val_ratio=0.0, test_ratio=0.0)
    assert len(dataset) == n_windows
    for epoch in [0, 7]:
        dataset.set_epoch_seed(epoch)
        starts = set()
        for index in range(len(dataset)):
            values, stamps, excluded = dataset[index]
            assert not excluded.any()
            assert values.shape == (4, 6)
            assert torch.isfinite(values).all()
            starts.add(tuple(stamps[0].tolist()))
        assert len(starts) == n_windows


@pytest.fixture
def qlib_dataset(tmp_path, monkeypatch):
    from finetune import dataset as module
    dates = pd.date_range('2022-12-25', periods=18, freq='D', name='datetime')
    features = ['open', 'high', 'low', 'close', 'volume', 'amount']
    frame = pd.DataFrame({name: np.arange(18, dtype=float) ** 2 + i for i, name in enumerate(features)}, index=dates)
    for split in ['train', 'val']:
        data = frame.loc[:'2022-12-31'] if split == 'train' else frame
        save_frames(tmp_path / f'{split}_data.npz', {'symbol': data})
    config = SimpleNamespace(dataset_path=str(tmp_path), seed=5, lookback_window=3,
                             predict_window=1, n_train_iter=1000, n_val_iter=1000,
                             feature_list=features,
                             time_feature_list=['minute', 'hour', 'weekday', 'day', 'month'],
                             clip=1000, train_time_range=['2022-01-01', '2022-12-31'])
    monkeypatch.setattr(module, 'Config', lambda: config)
    return module.QlibDataset, frame


@pytest.fixture
def worker_ipc():
    import socket
    import pytest_socket

    pytest_socket.enable_socket()
    pytest_socket.disable_socket(allow_unix_socket=True)
    with pytest.raises(pytest_socket.SocketBlockedError):
        socket.socket(socket.AF_INET)


def test_qlib_context_is_retained_but_targets_have_disjoint_ownership(qlib_dataset):
    cls, frame = qlib_dataset
    dataset = cls('val')
    x, stamps, excluded = dataset[0]
    assert excluded.tolist() == [True, True, True, True, False]
    assert (~excluded[1:]).sum() == 1
    # Context remains in the model input; normalization uses just its lookback.
    symbol, start = dataset.indices[0]
    raw = frame.iloc[start:start + dataset.window].to_numpy()
    expected = (raw - raw[:3].mean(0)) / (raw[:3].std(0) + 1e-5)
    np.testing.assert_allclose(x.numpy(), expected, rtol=1e-5, atol=1e-5)
    for index, (_, start) in enumerate(dataset.indices):
        _, _, mask = dataset[index]
        dates = frame.index[start:start + dataset.window]
        assert (dates[~mask.numpy()] > pd.Timestamp('2022-12-31')).all()
    assert not cls('train')[0][2].any()
    first = dataset[0]
    dataset[1]
    assert all(torch.equal(a, b) for a, b in zip(first, dataset[0]))
    dataset.set_epoch_seed(99)
    assert all(torch.equal(a, b) for a, b in zip(first, dataset[0]))


def test_qlib_workers_and_ranks_do_not_duplicate_scored_windows(qlib_dataset, worker_ipc):
    cls, _ = qlib_dataset
    dataset = cls('val')
    seen = []
    counts = []
    for rank in range(4):
        sampler = ValidationSampler(dataset, num_replicas=4, rank=rank)
        entries = list(sampler)
        counts.append(len(entries))
        seen.extend(index for index, padding in entries if not padding)
        for index, padding in entries:
            if padding:
                assert dataset[(index, padding)][2].all()
    assert len(set(counts)) == 1
    assert sorted(seen) == list(range(len(dataset)))
    serial = list(DataLoader(dataset, batch_size=2, num_workers=0))
    workers = list(DataLoader(dataset, batch_size=2, num_workers=2, timeout=20))
    assert len(serial) == len(workers)
    for left, right in zip(serial, workers):
        assert all(torch.equal(a, b) for a, b in zip(left, right))


def test_masked_reconstruction_ignores_only_unowned_targets():
    prediction = torch.zeros(1, 4, 2, requires_grad=True)
    target = torch.ones_like(prediction)
    exclude = torch.tensor([[True, True, False, False]])
    loss = masked_reconstruction_loss(prediction, target, exclude)
    changed = target.clone()
    changed[exclude] = 100
    assert torch.equal(loss, masked_reconstruction_loss(prediction, changed, exclude))
    changed[~exclude] = 3
    assert masked_reconstruction_loss(prediction, changed, exclude) > loss
    loss.backward()
    assert not prediction.grad[exclude].any()
    assert prediction.grad[~exclude].abs().sum() > 0
    assert masked_reconstruction_loss(prediction, target, torch.ones_like(exclude)) == 0


def test_masked_next_token_loss_ignores_only_unowned_targets():
    from model.module import DualHead
    head = DualHead(s1_bits=2, s2_bits=2, d_model=4)
    logits = torch.tensor([[[4., 2., 1., 0.]] * 4], requires_grad=True)
    labels = torch.zeros((1, 4), dtype=torch.long)
    exclude = torch.tensor([[True, True, False, False]])
    original = head.compute_loss(logits, logits, labels, labels, padding_mask=exclude)[0]
    changed = labels.clone()
    changed[exclude] = 3
    assert torch.equal(original, head.compute_loss(logits, logits, changed, changed, padding_mask=exclude)[0])
    changed[~exclude] = 3
    assert head.compute_loss(logits, logits, changed, changed, padding_mask=exclude)[0] > original
    original.backward()
    assert not logits.grad[exclude].any()
    assert logits.grad[~exclude].abs().sum() > 0


def test_training_requires_cuda_even_when_cpu_explicit(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        training_device(SimpleNamespace(use_cuda=True, device_id=0))
    with pytest.raises(RuntimeError, match='CUDA'):
        training_device(SimpleNamespace(use_cuda=False, device_id=0))
    selected = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', selected.append)
    assert training_device(SimpleNamespace(use_cuda=True, device_id=3)) == torch.device('cuda:3')
    assert training_device(SimpleNamespace(use_cuda=True, device_id=3), 1) == torch.device('cuda:1')
    assert selected == [3, 1]


def test_capped_qlib_validation_samples_full_canonical_pool(qlib_dataset):
    cls, frame = qlib_dataset
    config = cls('train').config
    config.n_val_iter = 20
    data = {f'symbol-{i:02d}': frame.copy() for i in range(20)}
    path = Path(config.dataset_path) / 'val_data.npz'
    save_frames(path, data)
    first = cls('val')
    assert len(first) == 20
    assert len(set(first.indices)) == 20
    assert len({symbol for symbol, _ in first.indices}) > 2
    save_frames(path, dict(reversed(list(data.items()))))
    second = cls('val')
    assert first.indices == second.indices
    config.n_val_iter = 10000
    full = cls('val')
    assert set(first.indices) <= set(full.indices)
    assert first.indices != full.indices[:20]
    owned = []
    for rank in range(3):
        owned.extend(index for index, padding in ValidationSampler(first, 3, rank) if not padding)
    assert sorted(owned) == list(range(20))


def test_qlib_rejects_validation_without_held_out_targets(qlib_dataset):
    cls, frame = qlib_dataset
    train = cls('train')
    assert len(train) > 0
    train.config.train_time_range[1] = str(frame.index[-1])
    with pytest.raises(ValueError, match='no owned targets'):
        cls('val')


def test_csv_rejects_validation_without_complete_windows(tmp_path):
    frame = pd.DataFrame({'timestamps': pd.date_range('2024-01-01', periods=8, freq='h')})
    for name in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        frame[name] = np.arange(8, dtype=float)
    path = tmp_path / 'short.csv'
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Validation dataset'):
        # Two validation rows and two context rows; one window needs six.
        CustomKlineDataset(path, data_type='val', lookback_window=2, predict_window=3,
                           train_ratio=.75, val_ratio=.25, test_ratio=0)


def test_capped_qlib_training_samples_full_pool_per_epoch(qlib_dataset, worker_ipc):
    from torch.utils.data.distributed import DistributedSampler

    cls, _ = qlib_dataset
    config = cls('train').config
    config.n_train_iter = 4
    config.lookback_window = 3
    config.predict_window = 2
    data = {}
    identity_to_symbol = {}
    # Exactly 10000 candidate windows exposes the real trainer's epoch*10000 alias.
    for symbol, first_date, windows in [
        ('AAA', '2022-01-01', 3334),
        ('BBB', '2022-05-01', 3333),
        ('CCC', '2022-09-01', 3333),
    ]:
        dates = pd.date_range(first_date, periods=windows + 5, freq='min', name='datetime')
        data[symbol] = pd.DataFrame({
            feature: np.arange(len(dates), dtype=float) ** 2 + offset
            for offset, feature in enumerate(config.feature_list)
        }, index=dates)
        for date in dates[:windows]:
            identity_to_symbol[(date.minute, date.hour, date.weekday(), date.day, date.month)] = symbol
    path = Path(config.dataset_path) / 'train_data.npz'
    save_frames(path, data)
    dataset = cls('train')

    def identities(instance):
        return [tuple(instance[index][1][0].tolist()) for index in range(len(instance))]

    observed = set()
    for epoch in range(30):
        dataset.set_epoch_seed(epoch * 10000)
        selected = identities(dataset)
        assert len(set(selected)) == 4
        observed.update(selected)
    assert {identity_to_symbol[identity] for identity in observed} == {'AAA', 'BBB', 'CCC'}
    dataset.set_epoch_seed(70000)
    selected = identities(dataset)
    dataset.set_epoch_seed(80000)
    assert identities(dataset) != selected
    dataset.set_epoch_seed(70000)
    assert identities(dataset) == selected

    # Reversing serialized insertion order must not change the selected windows.
    save_frames(path, dict(reversed(list(data.items()))))
    owned = []
    for rank in range(2):
        replica = cls('train')
        replica.set_epoch_seed(70000)
        assert identities(replica) == selected
        sampler = DistributedSampler(replica, num_replicas=2, rank=rank, shuffle=False)
        owned.extend(tuple(replica[index][1][0].tolist()) for index in sampler)
    assert len(set(owned)) == len(owned) == 4
    assert set(owned) == set(selected)

    serial = list(DataLoader(dataset, batch_size=2, num_workers=0))
    workers = list(DataLoader(dataset, batch_size=2, num_workers=2, timeout=20))
    for left, right in zip(serial, workers):
        assert all(torch.equal(a, b) for a, b in zip(left, right))


def test_persistent_workers_observe_qlib_epoch_changes(qlib_dataset, worker_ipc):
    cls, frame = qlib_dataset
    config = cls('train').config
    config.n_train_iter = 4
    save_frames(Path(config.dataset_path) / 'train_data.npz', {'A': frame, 'B': frame * 2})
    dataset = cls('train')
    loader = DataLoader(dataset, batch_size=2, num_workers=2, persistent_workers=True)
    observed = []
    for epoch in (0, 10000, 20000):
        dataset.set_epoch_seed(epoch)
        expected = list(DataLoader(dataset, batch_size=2, num_workers=0))
        actual = list(loader)
        for left, right in zip(expected, actual):
            assert all(torch.equal(a, b) for a, b in zip(left, right))
        observed.append(dataset.epoch_indices.copy())
    assert observed[0] != observed[1] != observed[2]


@pytest.mark.parametrize('family,kind', [('qlib', 'tokenizer'), ('qlib', 'predictor'),
                                      ('csv', 'tokenizer'), ('csv', 'predictor')])
def test_production_loaders_never_pad_duplicate_training_ownership(tmp_path, qlib_dataset, monkeypatch, family, kind):
    import importlib
    if family == 'qlib':
        cls, frame = qlib_dataset
        config = vars(cls('train').config).copy()
        config.update(batch_size=1, num_workers=0, persistent_workers=False, n_train_iter=11)
        save_frames(Path(config['dataset_path']) / 'train_data.npz', {'symbol': frame})
        trainer = importlib.import_module(f'finetune.train_{kind}')
    else:
        frame = pd.DataFrame({'timestamps': pd.date_range('2024-01-01', periods=28, freq='h')})
        for feature in ['open', 'high', 'low', 'close', 'volume', 'amount']:
            frame[feature] = np.arange(28, dtype=float) ** 2
        source = tmp_path / 'rank-bars.csv'
        frame.to_csv(source, index=False)
        config = SimpleNamespace(data_path=source, lookback_window=2, predict_window=1,
                                 clip=5., seed=12, train_ratio=.5, val_ratio=.5, test_ratio=0.,
                                 batch_size=1, num_workers=0, persistent_workers=False)
        module = 'finetune_tokenizer' if kind == 'tokenizer' else 'finetune_base_model'
        trainer = importlib.import_module(f'finetune_csv.{module}')
        monkeypatch.setattr(trainer.dist, 'is_initialized', lambda: True)
        monkeypatch.setattr(trainer.dist, 'get_world_size', lambda: 3)
    for epoch in (0, 1, 3):
        owned, windows = [], []
        for rank in range(3):
            if family == 'qlib':
                loader, _, dataset, _ = trainer.create_dataloaders(config, rank, 3)
            else:
                monkeypatch.setattr(trainer.dist, 'get_rank', lambda r=rank: r)
                loader, _, dataset, _, _, _ = trainer.create_dataloaders(config)
            assert len(dataset) == 11 and len(loader) == 3
            dataset.set_epoch_seed(epoch * 10000)
            loader.sampler.set_epoch(epoch)
            indices = list(loader.sampler)
            owned.extend(indices)
            windows.extend(tuple(dataset[index][1][0].tolist()) for index in indices)
        assert len(owned) == len(set(owned)) == 9
        assert len(windows) == len(set(windows)) == 9
