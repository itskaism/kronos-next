import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from finetune.utils.exact_resume import ExactResume, json_digest
from finetune_csv.config_loader import CustomFinetuneConfig
from finetune_csv.finetune_base_model import CustomKlineDataset
from finetune_csv.pooled_dataset import PooledKlineDataset, validate_sources
from finetune_csv.preprocessing import normalize_window_with_past_stats
from tests.test_multiasset_csv_contract import SPECS, contract_for


@pytest.fixture
def sources(tmp_path):
    result = []
    for index, spec in enumerate(SPECS[:2]):
        # Different levels and directions make crossing a symbol boundary observable.
        price = 100 + index * 1000 + np.arange(30.) * (1 if index == 0 else -2)
        frame = pd.DataFrame({"timestamps": pd.date_range("2024-01-01", periods=30, freq="5min", tz="UTC"),
                              "open": price, "high": price + 2, "low": price - 2, "close": price + 1})
        path = tmp_path / f"{spec[0]}.csv"
        frame.to_csv(path, index=False)
        result.append({"data_path": str(path), "contract": contract_for(spec)})
    return result


OPTIONS = dict(lookback_window=3, predict_window=2, clip=100., train_ratio=.6, val_ratio=.4, test_ratio=0.)


@pytest.mark.parametrize("kind", ["train", "val"])
def test_every_window_stays_in_one_instrument_across_epochs(sources, kind):
    pool = PooledKlineDataset(sources, data_type=kind, max_context=6, **OPTIONS)
    expected = []
    for child in pool.datasets:
        for start in range(len(child)):
            expected.append(normalize_window_with_past_stats(child._features[start:start + 6], 3, 100.))
    assert len(pool) == len(expected)
    for epoch in (0, 2):
        pool.set_epoch_seed(epoch)
        observed = [pool[index][0].numpy() for index in range(len(pool))]
        # Exactly the union of per-symbol windows, including both sides of the index boundary.
        assert sorted(value.tobytes() for value in observed) == sorted(value.tobytes() for value in expected)
    assert pool[(len(pool.datasets[0]), True)][2].all()


def test_future_values_do_not_change_a_pooled_windows_lookback(sources):
    before = PooledKlineDataset(sources, data_type="val", **OPTIONS)
    x_before, _, mask = before[0]
    assert mask.tolist() == [True, True, True, False, False, False]
    path = Path(sources[0]["data_path"])
    frame = pd.read_csv(path)
    frame.loc[18:20, ["open", "high", "low", "close"]] += 50
    frame.to_csv(path, index=False)
    after = PooledKlineDataset(sources, data_type="val", **OPTIONS)
    x_after, _, _ = after[0]
    torch.testing.assert_close(x_before[:3], x_after[:3], rtol=0, atol=0)
    assert not torch.equal(x_before[3:], x_after[3:])
    assert before.source_digest != after.source_digest


def config_file(tmp_path, sources, **data_changes):
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir(exist_ok=True)
    data = {"sources": sources, "lookback_window": 3, "predict_window": 2, "max_context": 6,
            "split_mode": "time", "train_end_time": "2024-01-01T01:25:00Z",
            "val_end_time": "2024-01-01T02:25:00Z", **data_changes}
    payload = {"data": data, "model_paths": {"base_save_path": str(tmp_path / "run"),
                "pretrained_tokenizer": str(checkpoint), "pretrained_predictor": str(checkpoint)},
               "training": {"batch_size": 2, "num_workers": 0}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


@pytest.mark.parametrize("pipeline", ["predictor", "tokenizer"])
def test_config_builds_pooled_loaders_in_both_pipelines(tmp_path, sources, pipeline):
    from finetune_csv import finetune_base_model, finetune_tokenizer
    config = CustomFinetuneConfig(str(config_file(tmp_path, sources)))
    trainer = finetune_base_model if pipeline == "predictor" else finetune_tokenizer
    train_loader, val_loader, train, val, *_ = trainer.create_dataloaders(config)
    assert isinstance(train, PooledKlineDataset) and isinstance(val, PooledKlineDataset)
    assert next(iter(train_loader))[0].shape == (2, 6, 6)
    assert next(iter(val_loader))[2][:, :3].any()
    assert config.get_basemodel_config()["data_sources"] == sources
    assert config.get_tokenizer_config()["data_sources"] == sources


def test_context_limit_and_ambiguous_sources_reject(tmp_path, sources):
    with pytest.raises(ValueError, match="max_context"):
        CustomFinetuneConfig(str(config_file(tmp_path, sources, max_context=5)))
    with pytest.raises(ValueError, match="max_context"):
        PooledKlineDataset(sources, max_context=5, **OPTIONS)
    with pytest.raises(ValueError, match="not both"):
        CustomFinetuneConfig(str(config_file(tmp_path, sources, data_path=sources[0]["data_path"])))
    bad = copy.deepcopy(sources)
    bad[1]["data_path"] = bad[0]["data_path"]
    with pytest.raises(ValueError, match="distinct"):
        validate_sources(bad)
    bad = copy.deepcopy(sources)
    bad[1]["contract"]["volume"] = "tick_count"
    with pytest.raises(ValueError, match="absent channels"):
        validate_sources(bad)


def recovery(tmp_path, dataset):
    torch.manual_seed(7)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=4)
    return ExactResume(model, optimizer, scheduler, {}, [dataset], tmp_path, steps_per_epoch=4)


def test_resume_binds_every_source_and_preserves_single_file_identity(tmp_path, sources):
    pool = PooledKlineDataset(sources, **OPTIONS)
    identity = recovery(tmp_path, pool).identity["datasets"][0]
    assert identity["source_sha256"] == json_digest([child.source_digest for child in pool.datasets])
    reversed_pool = PooledKlineDataset(list(reversed(sources)), **OPTIONS)
    assert recovery(tmp_path, reversed_pool).identity["datasets"][0] != identity
    single = CustomKlineDataset(sources[0]["data_path"], data_contract=sources[0]["contract"], **OPTIONS)
    assert recovery(tmp_path, single).identity["datasets"][0] == {
        "source_sha256": single.source_digest, "cohort": single.cohort_identity, "samples": len(single)}
    with Path(sources[1]["data_path"]).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="content changed"):
        recovery(tmp_path, pool)


def test_fixed_quota_epoch_uses_the_reported_actual_windows(tmp_path, sources):
    from collections import Counter
    from finetune.utils.training_utils import training_data_loaders
    from finetune_csv.multitimeframe import EPOCH_SEED_STRIDE

    names = [s['contract']['instrument'] for s in sources]
    policy = {'windows_per_instrument': dict(zip(names, [4, 16])), 'max_replays_per_window': 2}
    pool = PooledKlineDataset(sources, data_type='train', pool_sampling=policy, **OPTIONS)
    val = PooledKlineDataset(sources, data_type='val', **OPTIONS)
    assert val.cohort_identity == PooledKlineDataset(sources, data_type='val', pool_sampling=policy, **OPTIONS).cohort_identity
    def key(sample):
        return tuple(t.numpy().tobytes() for t in sample[:2])
    owners = {key(child.window_at(j)): name for name, child in zip(names, pool.datasets) for j in range(len(child))}
    def observed(epoch):
        pool.set_epoch_seed(epoch * EPOCH_SEED_STRIDE)
        result = Counter()
        for rank in range(2):
            loader, _, sampler, _ = training_data_loaders(pool, val, batch_size=2, world_size=2, rank=rank, seed=7, num_workers=0)
            sampler.set_epoch(epoch)
            for features, stamps, _ in loader:
                result.update(key((x, t)) for x, t in zip(features, stamps))
        return result
    first = observed(0)
    assert observed(1) != first and observed(0) == first
    for n in names:
        counts = [v for k, v in first.items() if owners[k] == n]
        assert sum(counts) == policy['windows_per_instrument'][n]
        assert len(counts) == pool.sampling_report[n]['unique'] and max(counts) <= 2
        assert sum(counts) - len(counts) == pool.sampling_report[n]['replays']
    altered = dict(policy, max_replays_per_window=3)
    assert pool.cohort_identity != PooledKlineDataset(sources, data_type='train', pool_sampling=altered, **OPTIONS).cohort_identity
    with pytest.raises(ValueError, match='divisible'):
        training_data_loaders(pool, val, batch_size=3, world_size=2, seed=7, num_workers=0)
    with pytest.raises(ValueError, match='replay limit'):
        PooledKlineDataset(sources, data_type='train', pool_sampling=dict(policy, max_replays_per_window=1), **OPTIONS)


@pytest.mark.parametrize('stage', ['predictor', 'tokenizer'])
def test_configured_trainer_observes_pool_budget(tmp_path, sources, stage):
    from finetune_csv import finetune_base_model, finetune_tokenizer
    names = [s['contract']['instrument'] for s in sources]
    policy = {'windows_per_instrument': dict(zip(names, [2, 4])), 'max_replays_per_window': 1}
    cfg = CustomFinetuneConfig(str(config_file(tmp_path, sources, pool_sampling=policy)))
    trainer = finetune_base_model if stage == 'predictor' else finetune_tokenizer
    train, valid, *_ = trainer.create_dataloaders(cfg)
    assert sum(len(x) for x, _, _ in train) == 6
    assert valid.dataset.sampling_report is None


@pytest.mark.parametrize("stage", ["predictor", "tokenizer"])
def test_joint_interval_quotas_reach_real_rank_batches(tmp_path, sources, stage):
    from collections import Counter
    from finetune.utils.training_utils import training_data_loaders
    from finetune_csv import finetune_base_model, finetune_tokenizer

    all_sources = list(sources)
    quotas = {}
    for src in sources:
        sym = src["contract"]["instrument"]
        df = pd.read_csv(src["data_path"]).iloc[::2].copy()
        path = tmp_path / f"{sym}-10.csv"
        df.to_csv(path, index=False)
        all_sources.append({"data_path": str(path), "contract": dict(src["contract"], bar_interval="10min")})
        quotas[sym] = {"5min": 4, "10min": 2}
    policy = {"windows_per_instrument_interval": quotas, "max_replays_per_window": 1}
    cfg = CustomFinetuneConfig(str(config_file(tmp_path, all_sources, pool_sampling=policy)))
    trainer = finetune_base_model if stage == "predictor" else finetune_tokenizer
    _, _, train, val, *_ = trainer.create_dataloaders(cfg)
    def key(x, t):
        return x.numpy().tobytes(), t.numpy().tobytes()
    owners = {}
    for src, child in zip(all_sources, train.datasets):
        c = src["contract"]
        for j in range(len(child)):
            owners[key(*child.window_at(j)[:2])] = (c["instrument"], c["bar_interval"])
    counts = Counter()
    for rank in range(2):
        loader, *_ = training_data_loaders(train, val, batch_size=2, world_size=2, rank=rank, seed=17, num_workers=0)
        for xs, ts, _ in loader:
            counts.update(owners[key(x,t)] for x,t in zip(xs,ts))
    assert counts == {(s,k):v for s, group in quotas.items() for k,v in group.items()}
    assert all(cell["replays"] == 0 for group in train.sampling_report.values() for cell in group.values())
    assert val.sampling_report is None and len(val) == sum(map(len,val.datasets))
    alias = copy.deepcopy(all_sources)
    alias[-1]["contract"]["bar_interval"] = "300s"
    with pytest.raises(ValueError, match="distinct instrument/interval"):
        validate_sources(alias, policy=policy)
    broken = copy.deepcopy(policy)
    del broken["windows_per_instrument_interval"][sym]["10min"]
    with pytest.raises(ValueError, match="exactly its declared intervals"):
        CustomFinetuneConfig(str(config_file(tmp_path, all_sources, pool_sampling=broken)))


def test_open_label_crossing_cutoff_and_delayed_bar_cannot_enter_train(sources):
    source = sources[0]; path=Path(source["data_path"])
    c = dict(source["contract"], bar_timestamp="open", available_at_col="delivery")
    frame = pd.read_csv(path)
    frame["delivery"] = pd.to_datetime(frame["timestamps"]) + pd.Timedelta(minutes=5)
    frame.to_csv(path,index=False)
    opts = dict(data_type="train", split_mode="time", train_end_time="2024-01-01T01:25Z",
                val_end_time="2024-01-01T02:25Z", **OPTIONS)
    child=CustomKlineDataset(path, data_contract=c, **opts)
    assert child.timestamps.max() == pd.Timestamp("2024-01-01T01:20Z")
    frame.loc[0,"delivery"] += pd.Timedelta(minutes=1)
    frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match="delayed observations"):
        CustomKlineDataset(path, data_contract=c, **opts)
