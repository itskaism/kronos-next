"""Frozen OHLC cohorts and balanced homogeneous batches for one shared model."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler
from model.timeframes import TIMEFRAME_IDS, validate_timeframes
from .preprocessing import FEATURES, load_managed_ohlc, normalize_window_with_past_stats
from finetune.utils.exact_resume import file_digest, json_digest

# Trainers pass ``set_epoch_seed(epoch * EPOCH_SEED_STRIDE)``; schema3 rotation
# recovers the ordinal epoch from that contract instead of guessing it.
EPOCH_SEED_STRIDE = 10000
VALIDATION_POLICY_V2 = "paired-v2"

def expected_window_counts(spec, policy, schema):
    """Manifest counts describe owned draws, never distributed padding."""
    counts = spec["split_counts"]
    unique_train = max(0, counts["train"] - spec["lookback"] - spec["horizon"] + 1)
    unique_val = counts["validation"] // spec["horizon"] if counts["train"] >= spec["lookback"] else 0
    quota = policy["windows_per_timeframe"]
    draws = min(quota, unique_train * policy["max_replays_per_window"]) if schema == 3 else quota
    val_quota = policy["validation_windows_per_timeframe"] if schema == 3 else quota
    return {"train_unique_windows": unique_train, "train_sampled_unique_windows": min(draws, unique_train),
            "train_replay_windows": max(0, draws - unique_train), "train_windows_per_epoch": draws,
            "validation_unique_windows": unique_val, "validation_sampled_windows": min(val_quota, unique_val),
            "validation_replay_windows": 0}


def build_validation_cohort(manifest):
    """Independent development identity: no job paths or training hyperparameters.

    ``sampling.validation_policy == "paired-v2"`` selects the current cohort:
    paper decoding, per-origin paired errors against pretrained and last-close
    persistence, bootstrap intervals and a macro over well-evidenced timeframes.
    Manifests without that key keep their historical schema1 cohort identity.
    """
    policy = manifest["sampling"]
    frames = {}
    for name in manifest["timeframes"]:
        spec = manifest["frames"][name]
        counts = expected_window_counts(spec, policy, 3)
        eligible = counts["validation_unique_windows"]
        size = min(eligible, policy["validation_origins_per_timeframe"])
        selected = ([eligible // 2] if size == 1 else
                    [index * (eligible - 1) // (size - 1) for index in range(size)])
        frames[name] = {"fit_sha256": spec["fit_sha256"], "lookback": spec["lookback"],
                        "horizon": spec["horizon"], "train_rows": spec["split_counts"]["train"],
                        "validation_rows": spec["split_counts"]["validation"],
                        "ce_window_count": counts["validation_sampled_windows"],
                        "forecast_origins": [spec["split_counts"]["train"] - 1 + index * spec["horizon"]
                                             for index in selected]}
    if policy.get("validation_policy") == VALIDATION_POLICY_V2:
        cohort = {"schema": 2, "timeframes": list(manifest["timeframes"]), "source_sha256": manifest["source_sha256"],
                  "seed": 17, "sample_count": 10, "temperature": 0.6, "top_p": 0.9,
                  "context_policy": "retain-history-through-horizon",
                  "metric": "terminal-close-mae-paired-v2", "macro_min_origins": 32,
                  "bootstrap_resamples": 2000, "frames": frames}
    else:
        cohort = {"schema": 1, "timeframes": list(manifest["timeframes"]), "source_sha256": manifest["source_sha256"],
                  "seed": 17, "sample_count": 8, "context_policy": "retain-history-through-horizon",
                  "metric": "terminal-close-mae-relative-to-pretrained-v1", "frames": frames}
    cohort["identity"] = json_digest(cohort)
    return cohort


def validate_schema3_manifest(manifest):
    names = validate_timeframes(manifest["timeframes"])
    if (not names or set(names) != set(manifest["frames"])
            or names != tuple(name for name in TIMEFRAME_IDS if name in names)):
        raise ValueError("Unified manifest timeframe registry differs from its frames")
    policy = manifest["sampling"]
    for key, low, high in (("max_replays_per_window", 1, 4), ("windows_per_timeframe", 32, 8192),
                           ("validation_windows_per_timeframe", 1, 8192),
                           ("validation_origins_per_timeframe", 1, 1024), ("requested_lookback", 16, 512),
                           ("horizon", 1, 128), ("seed", 0, 4294967295)):
        value = policy.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid frozen sampling policy: {key}")
    if "validation_policy" in policy and policy["validation_policy"] != VALIDATION_POLICY_V2:
        raise ValueError("Invalid frozen sampling policy: validation_policy")
    if policy["requested_lookback"] + policy["horizon"] > 512:
        raise ValueError("Frozen context exceeds pretrained limit")
    for name in names:
        spec = manifest["frames"][name]
        if (type(spec["lookback"]) is not int or spec["lookback"] < 1
                or type(spec["horizon"]) is not int or spec["horizon"] != policy["horizon"]
                or any(type(spec["split_counts"].get(key)) is not int or spec["split_counts"][key] < 1
                       for key in ("train", "validation", "test"))):
            raise ValueError(f"{name}: invalid frozen context or partition")
        if any(type(value) is not int for value in spec["sampling"].values()):
            raise ValueError(f"{name}: frozen window counts must be integers")
        counts = expected_window_counts(spec, policy, 3)
        if not counts["train_unique_windows"] or not counts["validation_unique_windows"] or spec["sampling"] != counts:
            raise ValueError(f"{name}: frozen window counts differ from fit partition")
    cohort = manifest.get("validation_cohort")
    if not isinstance(cohort, dict):
        raise ValueError("Independent validation cohort missing")
    body = dict(cohort)
    identity = body.pop("identity", None)
    if identity != json_digest(body) or cohort != build_validation_cohort(manifest):
        raise ValueError("Independent validation cohort changed")


def macro_validation(totals):
    """Score each supported timeframe equally; absent/nonfinite evidence fails."""
    from finetune.utils.training_utils import validation_mean
    if not totals:
        raise ValueError("Macro validation needs every selected timeframe")
    losses = {name: validation_mean(loss_sum, int(count)) for name, (loss_sum, count) in totals.items()}
    if not all(math.isfinite(loss) for loss in losses.values()):
        raise ValueError("Per-timeframe validation produced nonfinite loss")
    return sum(losses.values()) / len(losses), losses


def load_frozen_frames(config):
    manifest = config.multitimeframe_manifest
    body = dict(manifest)
    identity = body.pop("identity")
    schema = manifest.get("schema_version")
    if schema not in (2, 3) or json_digest(body) != identity:
        raise ValueError("Unified training requires an intact schema2 or schema3 manifest")
    if schema == 3:
        validate_schema3_manifest(manifest)
    names = validate_timeframes(manifest["timeframes"])
    if not names or set(names) != set(manifest["frames"]):
        raise ValueError("Unified manifest timeframe registry differs from its frames")
    root = Path(config.multitimeframe_root).resolve()
    anchor = root / "data.json"
    if anchor.is_symlink() or json.loads(anchor.read_text()) != manifest:
        raise ValueError("Unified manifest differs from frozen data.json")
    policy = manifest["sampling"]
    if config.seed != policy["seed"] or config.windows_per_timeframe != policy["windows_per_timeframe"]:
        raise ValueError("Training sampling differs from the frozen manifest")
    if schema == 3:
        for key in ("max_replays_per_window", "validation_windows_per_timeframe", "validation_origins_per_timeframe"):
            if getattr(config, key, policy[key]) != policy[key]:
                raise ValueError("Training sampling differs from the frozen manifest")
    if config.lookback_window != policy["requested_lookback"] or config.predict_window != policy["horizon"]:
        raise ValueError("Training context differs from the frozen manifest")
    for attribute, key in (("train_end_time", "train_end"), ("val_end_time", "validation_end"),
                           ("test_end_time", "test_end")):
        value = getattr(config, attribute, None)
        if value is not None and pd.Timestamp(value) != pd.Timestamp(policy[key]):
            raise ValueError("Training split boundaries differ from the frozen manifest")
    frames = {}
    for name in names:
        spec = manifest["frames"][name]
        if spec["timeframe"] != name or spec["timeframe_id"] != TIMEFRAME_IDS[name]:
            raise ValueError(f"{name}: timeframe identity mismatch")
        path = root / spec["fit_file"]
        if spec["fit_file"] != f"fit/{name}.csv" or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"{name}: invalid private fit path")
        # Loader digest is of the actual bytes consumed, not just the manifest.
        contract = dict(spec["contract"], expected_sha256=spec["fit_sha256"])
        df = load_managed_ohlc(path, contract)
        stamps = pd.DatetimeIndex(df.timestamps)
        counts = spec["split_counts"]
        train_end, val_end = pd.Timestamp(policy["train_end"]), pd.Timestamp(policy["validation_end"])
        if (len(df) != counts["train"] + counts["validation"] or not len(df)
                or stamps[-1] > val_end or int((stamps <= train_end).sum()) != counts["train"]):
            raise ValueError(f"{name}: fit split contains wrong rows or held-out labels")
        lookback, horizon = spec["lookback"], spec["horizon"]
        expected_lookback = min(policy["requested_lookback"], {"MN1": 12, "W1": 52}.get(name, policy["requested_lookback"]))
        if lookback != expected_lookback or horizon != policy["horizon"]:
            raise ValueError(f"{name}: effective context differs from the frozen policy")
        unique_train = max(0, counts["train"] - lookback - horizon + 1)
        unique_val = counts["validation"] // horizon
        if not unique_train or not unique_val:
            raise ValueError(f"{name}: insufficient train/validation windows")
        expected_sampling = expected_window_counts(spec, policy, schema)
        if spec["sampling"] != expected_sampling:
            raise ValueError(f"{name}: frozen window counts differ from fit bytes")
        values = np.zeros((len(df), len(FEATURES)), dtype=np.float32)
        values[:, :4] = df[FEATURES[:4]].to_numpy(dtype=np.float32, copy=False)
        time_values = np.column_stack((stamps.minute, stamps.hour, stamps.weekday, stamps.day, stamps.month,
                                       np.full(len(stamps), TIMEFRAME_IDS[name]))).astype(np.float32)
        frames[name] = (values, time_values)
    return frames, str(anchor), file_digest(anchor)


class UnifiedTimeframeDataset(Dataset):
    """Compact arrays shared by train/validation; no materialized window corpus."""

    def __init__(self, config, data_type, frames, anchor, anchor_digest):
        self.manifest = config.multitimeframe_manifest
        self.names = tuple(self.manifest["timeframes"])
        self.data_type = data_type
        self.frames = frames
        self.data_path = anchor
        self.source_digest = anchor_digest
        self.seed = config.seed
        self.clip = config.clip
        self.quota = config.windows_per_timeframe
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.counts = {name: self.manifest["frames"][name]["sampling"][
            "train_windows_per_epoch" if data_type == "train" else "validation_sampled_windows"] for name in self.names}
        self.cohort_identity = json_digest({"manifest": self.manifest, "kind": data_type,
                                            "registry": dict(TIMEFRAME_IDS), "clip": self.clip,
                                            "mask_policy": "only forecast target rows; horizon-stride unique validation v1"})
        if self.manifest["schema_version"] == 3 and data_type == "val":
            self.cohort_identity = self.manifest["validation_cohort"]["identity"]

    def __len__(self):
        return sum(self.counts.values())

    def set_epoch_seed(self, epoch):
        if self.manifest["schema_version"] == 3 and self.data_type == "train" and epoch % EPOCH_SEED_STRIDE:
            raise ValueError("schema3 training expects set_epoch_seed(epoch * EPOCH_SEED_STRIDE)")
        self._shared_epoch.fill_(epoch)

    def window_start(self, name, index):
        spec = self.manifest["frames"][name]
        if self.data_type == "val":
            count = spec["sampling"]["validation_unique_windows"]
            size = self.counts[name]
            selected = count // 2 if size == 1 else index * (count - 1) // (size - 1)
            return spec["split_counts"]["train"] - spec["lookback"] + selected * spec["horizon"]
        count = spec["sampling"]["train_unique_windows"]
        epoch = int(self._shared_epoch.item())
        if self.manifest["schema_version"] == 3:
            # The ordinal epoch advances rotation by one position per epoch.
            epoch //= EPOCH_SEED_STRIDE
            draws = self.counts[name]
            rng = random.Random(self.seed + TIMEFRAME_IDS[name] * 10007)
            offset = rng.randrange(count)
            if count >= draws:
                # Visit every position in each stratum before repeating it.
                left, right = index * count // draws, (index + 1) * count // draws
                return left + (offset + index * 104729 + epoch) % (right - left)
            stride = rng.randrange(1, count + 1)
            while math.gcd(stride, count) != 1:
                stride = stride % count + 1
            # A bounded cyclic permutation: each start appears at most cap times.
            return (offset + (index + epoch * draws) * stride) % count
        rng = random.Random(self.seed + epoch * 1000003 + TIMEFRAME_IDS[name] * 10007)
        if count >= self.quota:
            # One window per chronological stratum, rotating deterministically.
            left, right = index * count // self.quota, (index + 1) * count // self.quota
            offset = rng.randrange(count)
            return left + (offset + index * 104729) % (right - left)
        offset = rng.randrange(count)
        stride = rng.randrange(1, count + 1)
        while math.gcd(stride, count) != 1:
            stride = stride % count + 1
        return (offset + index * stride) % count

    def __getitem__(self, index):
        timeframe_index, sample_index, padding = index
        name = self.names[timeframe_index]
        spec = self.manifest["frames"][name]
        start = self.window_start(name, sample_index)
        lookback = spec["lookback"]
        stop = start + lookback + spec["horizon"]
        values, stamps = self.frames[name]
        x = normalize_window_with_past_stats(values[start:stop], lookback, self.clip)
        mask = torch.zeros(stop - start, dtype=torch.bool)
        mask[:lookback] = True
        if padding:
            mask.fill_(True)
        return torch.from_numpy(x), torch.from_numpy(stamps[start:stop]), mask


class HomogeneousBatchSampler(Sampler):
    """Homogeneous owned draws; rank padding is masked, never scored evidence."""

    def __init__(self, dataset, batch_size, *, rank=0, world_size=1):
        self.dataset, self.batch_size = dataset, batch_size
        self.rank, self.world_size = rank, world_size
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        width = self.batch_size * self.world_size
        return sum((count + width - 1) // width for count in self.dataset.counts.values())

    def __iter__(self):
        width = self.batch_size * self.world_size
        schedule = []
        rng = random.Random(self.dataset.seed + self.epoch)
        for tf_index, name in enumerate(self.dataset.names):
            indices = list(range(self.dataset.counts[name]))
            if self.dataset.data_type == "train":
                rng.shuffle(indices)
            for start in range(0, len(indices), width):
                schedule.append((tf_index, indices[start:start + width]))
        if self.dataset.data_type == "train":
            rng.shuffle(schedule)
        for tf_index, indices in schedule:
            local = indices[self.rank::self.world_size]
            yield [(tf_index, index, False) for index in local] if local else [(tf_index, indices[0], True)]


def create_unified_dataloaders(config):
    frames, anchor, digest = load_frozen_frames(config)
    train = UnifiedTimeframeDataset(config, "train", frames, anchor, digest)
    val = UnifiedTimeframeDataset(config, "val", frames, anchor, digest)
    ddp = dist.is_available() and dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    train_sampler = HomogeneousBatchSampler(train, config.batch_size, rank=rank, world_size=world)
    val_sampler = HomogeneousBatchSampler(val, config.batch_size, rank=rank, world_size=world)
    options = {"num_workers": config.num_workers, "pin_memory": True,
               "persistent_workers": getattr(config, "persistent_workers", False) and config.num_workers > 0}
    train_loader = DataLoader(train, batch_sampler=train_sampler,
                              generator=torch.Generator().manual_seed(config.seed), **options)
    val_loader = DataLoader(val, batch_sampler=val_sampler,
                            generator=torch.Generator().manual_seed(config.seed + 1), **options)
    return train_loader, val_loader, train, val, train_sampler, val_sampler
