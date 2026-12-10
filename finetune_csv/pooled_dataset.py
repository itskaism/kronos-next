"""Pool independent instrument windows without joining their row streams."""
from __future__ import annotations

from bisect import bisect_right
import copy
from itertools import accumulate
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

from finetune.utils.exact_resume import json_digest
from .preprocessing import validate_data_contract


INTERVAL_QUOTAS = "windows_per_instrument_interval"


def _joint(policy):
    return isinstance(policy, dict) and INTERVAL_QUOTAS in policy


def validate_sources(sources, *, policy=None):
    """Require distinct source strata with compatible clocks and feature presence."""
    if not isinstance(sources, list) or len(sources) < 2:
        raise ValueError("data.sources must list at least two instrument files")
    paths, instruments, signatures = set(), set(), set()
    joint = _joint(policy)
    declarations = {}
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"data_path", "contract"}:
            raise ValueError("Each data.sources entry requires exactly data_path and contract")
        if not isinstance(source["data_path"], str) or not source["data_path"]:
            raise ValueError("Each pooled data_path must be a nonempty path")
        path = str(Path(source["data_path"]).resolve())
        if path in paths:
            raise ValueError("Pooled source files must be distinct")
        paths.add(path)
        contract = source["contract"]
        validate_data_contract(contract)
        symbol, interval = contract["instrument"], contract["bar_interval"]
        key = symbol
        if joint:
            key = (symbol, interval if interval == "calendar_month" else pd.Timedelta(interval))
            identity = {k: v for k, v in contract.items() if k not in
                        ("bar_interval", "bar_timestamp", "expected_sha256", "available_at_col", "as_of")}
            if declarations.setdefault(symbol, identity) != identity:
                raise ValueError(f"{symbol}: intervals disagree on instrument or feed semantics")
        if key in instruments:
            raise ValueError("Pooled sources require distinct instrument/interval strata" if joint else
                             "Pooled sources require one file per distinct instrument")
        instruments.add(key)
        signatures.add((contract["timezone"], None if joint else interval,
                        contract["volume"] == "absent", contract["amount"] == "absent"))
    if len(signatures) != 1:
        raise ValueError("Pooled sources require the same timezone, bar interval and absent channels")
    return copy.deepcopy(sources)


def validate_pool_sampling(policy, sources):
    field = INTERVAL_QUOTAS if _joint(policy) else "windows_per_instrument"
    if not isinstance(policy, dict) or set(policy) != {field, "max_replays_per_window"}:
        raise ValueError("pool_sampling requires one quota map and max_replays_per_window")
    quotas, cap = policy[field], policy["max_replays_per_window"]
    strata = {}
    for s in sources:
        c = s["contract"]
        strata.setdefault(c["instrument"], set()).add(c["bar_interval"])
    if not isinstance(quotas, dict) or set(quotas) != set(strata):
        raise ValueError(f"{field} must name every pooled instrument exactly")
    for symbol, intervals in strata.items():
        values = [quotas[symbol]]
        if field == INTERVAL_QUOTAS:
            cell = quotas[symbol]
            if not isinstance(cell, dict) or set(cell) != intervals:
                raise ValueError(f"{symbol}: quota map must cover exactly its declared intervals")
            values = cell.values()
        if any(type(q) is not int or q <= 0 for q in values):
            raise ValueError(f"{field} requires positive integer quotas")
    if type(cap) is not int or not 1 <= cap <= 4:
        raise ValueError("max_replays_per_window must be 1..4, including the first draw")
    return copy.deepcopy(policy)


def quota_window_index(draw, available, quota, epoch):
    """Select a chronological window for a validated zero-based draw and ordinal epoch."""
    if quota >= available:
        return (draw + epoch) % available
    left, right = draw * available // quota, (draw + 1) * available // quota
    return left + (epoch % (right - left))


class PooledKlineDataset(Dataset):
    """Concatenate dataset indexes, never data rows, for several instruments.

    Each child independently applies the ordinary feed contract, chronological
    split, boundary ownership and lookback-only normalization. Epoch shuffling
    changes the window inside a child without crossing its instrument boundary.
    Sampling is proportional to each instrument's number of complete windows.
    """

    def __init__(self, sources, *, max_context=512, pool_sampling=None, **window_options):
        # Local import avoids a cycle with the public CSV trainer's dataset class.
        from .finetune_base_model import CustomKlineDataset

        joint = _joint(pool_sampling)
        self.sources = validate_sources(sources, policy=pool_sampling)
        if joint and window_options.get("split_mode") != "time":
            raise ValueError("joint interval quotas require explicit shared time cutoffs")
        window = window_options.get("lookback_window", 90) + window_options.get("predict_window", 10) + 1
        if type(max_context) is not int or max_context < window:
            raise ValueError("lookback_window + predict_window + 1 must be <= max_context")
        self.datasets = [CustomKlineDataset(source["data_path"], data_contract=source["contract"],
                                            **window_options) for source in self.sources]
        counts = [len(dataset) for dataset in self.datasets]
        self.sampling_report = None
        if pool_sampling is not None:
            policy = validate_pool_sampling(pool_sampling, self.sources)
            if self.datasets[0].data_type == "train":
                self.sampling_report = {}
                for i, s in enumerate(self.sources):
                    symbol = s["contract"]["instrument"]
                    interval = s["contract"]["bar_interval"]
                    if joint:
                        draws = policy[INTERVAL_QUOTAS][symbol][interval]
                        report, key = self.sampling_report.setdefault(symbol, {}), interval
                    else:
                        draws = policy["windows_per_instrument"][symbol]
                        report, key = self.sampling_report, symbol
                    available = counts[i]
                    if draws > available * policy["max_replays_per_window"]:
                        raise ValueError(f"{symbol}: quota exceeds the permitted replay limit")
                    report[key] = {"available": available, "draws": draws,
                                   "unique": min(available, draws), "replays": max(0, draws - available)}
                    counts[i] = draws
        self.cumulative_sizes = tuple(accumulate(counts))
        self.source_files = tuple((dataset.data_path, dataset.source_digest) for dataset in self.datasets)
        self.source_digest = json_digest([digest for _, digest in self.source_files])
        self.cohort_identity = json_digest({"kind": "pooled_instruments_v1",
                                            "children": [dataset.cohort_identity for dataset in self.datasets]})
        if self.sampling_report is not None:
            self.cohort_identity = json_digest({"kind": "pooled_quota_v1", "base": self.cohort_identity,
                                                "sampling": policy})
        self.observed_feature_indices = self.datasets[0].observed_feature_indices
        self.absent_features = self.datasets[0].absent_features

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, index):
        padding = False
        if isinstance(index, tuple):
            index, padding = index
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Pooled dataset index is out of range")
        child = bisect_right(self.cumulative_sizes, index)
        start = self.cumulative_sizes[child - 1] if child else 0
        if self.sampling_report is not None:
            from .multitimeframe import EPOCH_SEED_STRIDE
            dataset = self.datasets[child]
            epoch = int(dataset._shared_epoch.item()) // EPOCH_SEED_STRIDE
            draw = quota_window_index(index - start, len(dataset), self.cumulative_sizes[child] - start, epoch)
            return dataset.window_at(draw, padding)
        return self.datasets[child][(index - start, padding)]

    def set_epoch_seed(self, epoch):
        if self.sampling_report is not None:
            from .multitimeframe import EPOCH_SEED_STRIDE
            if epoch < 0 or epoch % EPOCH_SEED_STRIDE:
                raise ValueError("quota sampling expects a nonnegative epoch times EPOCH_SEED_STRIDE")
        for dataset in self.datasets:
            dataset.set_epoch_seed(epoch)


def make_csv_dataset(config, data_type):
    """Use the unchanged single-file path unless a pool was explicitly configured."""
    from .finetune_base_model import CustomKlineDataset

    options = dict(data_type=data_type, lookback_window=config.lookback_window,
                   predict_window=config.predict_window, clip=config.clip,
                   seed=config.seed + (data_type == "val"), train_ratio=config.train_ratio,
                   val_ratio=config.val_ratio, test_ratio=config.test_ratio,
                   split_mode=getattr(config, "split_mode", "ratio"),
                   train_end_time=getattr(config, "train_end_time", None),
                   val_end_time=getattr(config, "val_end_time", None),
                   test_end_time=getattr(config, "test_end_time", None))
    if data_type != "train":
        options["boundary_context"] = getattr(config, "boundary_context", True)
    sources = getattr(config, "data_sources", None)
    if sources is not None:
        if getattr(config, "multitimeframe_manifest", None) is not None:
            raise ValueError("Pooled symbols and managed multi-timeframe training are separate modes")
        return PooledKlineDataset(sources, max_context=getattr(config, "max_context", 512),
                                  pool_sampling=getattr(config, "pool_sampling", None), **options)
    return CustomKlineDataset(config.data_path, data_contract=getattr(config, "data_contract", None), **options)
