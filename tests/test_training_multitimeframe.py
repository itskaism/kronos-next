"""Behavioral coverage for frozen multi-timeframe cohorts, not empirical claims."""
import json
import copy
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from finetune.utils.exact_resume import file_digest, json_digest
from finetune_csv.finetune_base_model import create_dataloaders
from finetune_csv.multitimeframe import (EPOCH_SEED_STRIDE, HomogeneousBatchSampler, build_validation_cohort,
                                       expected_window_counts, load_frozen_frames)
from finetune_csv.preprocessing import load_managed_ohlc
from kronos_ops.qdm_dataset import publish_qdm_csv
from kronos_ops.training_data import (TIMEFRAMES, aggregate_timeframe, atomic_json,
                                      capped_indices, curate_data, validate_settings, verify_data)
from model.timeframes import TIMEFRAME_IDS, TIMEFRAME_NAMES


def source_contract():
    return {"instrument": "XAUUSD", "market_type": "otc_spot", "feed": "synthetic unit fixture",
            "quote_convention": "bid", "price_unit": "USD per troy ounce", "timezone": "UTC",
            "bar_timestamp": "open", "bar_interval": "1min", "volume": "absent", "amount": "absent",
            "missing_feature_encoding": "zero_sentinel", "source": "unit fixture",
            "rights_reference": "test-owned", "evidence_reference": "test-owned"}


def bars(stamps):
    prices = np.arange(len(stamps), dtype=float) + 2000
    return pd.DataFrame({"timestamps": pd.to_datetime(stamps, utc=True), "open": prices,
                         "high": prices + 2, "low": prices - 1, "close": prices + 1})


def test_months_are_calendar_closed_and_boundary_close_belongs_to_previous_month():
    source = bars(["2024-01-01T00:01:00Z", "2024-01-31T23:59:00Z", "2024-02-01T00:00:00Z",
                   "2024-02-01T00:01:00Z", "2024-02-29T23:59:00Z", "2024-03-01T00:00:00Z",
                   "2024-03-01T00:01:00Z", "2024-04-01T00:00:00Z"])
    result, diagnostic = aggregate_timeframe(source, "MN1", pd.Timestamp("2024-04-01T00:00:00Z"))
    assert result.timestamps.tolist() == list(pd.date_range("2024-02-01", periods=3, freq="MS", tz="UTC"))
    assert result.close.tolist() == [2003, 2006, 2008]
    assert diagnostic["observed_source_bars_used"] == 8
    assert diagnostic["source_count_min"] == 2
    assert "no exchange-calendar completeness claim" in diagnostic["coverage_policy"]
    clipped, diagnostic = aggregate_timeframe(source, "MN1", pd.Timestamp("2024-03-15T00:00:00Z"))
    assert len(clipped) == 2 and diagnostic["excluded_unclosed_bins"] == 1


def test_week_is_iso_monday_not_epoch_thursday_and_keeps_internal_gaps():
    source = bars(["2024-01-01T00:01:00Z", "2024-01-05T15:00:00Z", "2024-01-08T00:00:00Z",
                   "2024-01-08T00:01:00Z", "2024-01-15T00:00:00Z"])
    result, diagnostic = aggregate_timeframe(source, "W1", pd.Timestamp("2024-01-15T00:00:00Z"))
    assert result.timestamps.tolist() == [pd.Timestamp("2024-01-08T00:00:00Z"), pd.Timestamp("2024-01-15T00:00:00Z")]
    assert result.close.tolist() == [2003, 2005]
    assert diagnostic["observed_source_bars_used"] == 5
    partial, diagnostic = aggregate_timeframe(source.iloc[1:], "W1", pd.Timestamp("2024-01-15T00:00:00Z"))
    assert len(partial) == 1 and diagnostic["excluded_partial_bins"] == 1


def test_m1_gaps_remain_absent_and_origin_selection_is_bounded():
    source = bars(["2024-01-01T00:01:00Z", "2024-01-01T00:03:00Z"])
    result, diagnostic = aggregate_timeframe(source, "M1", pd.Timestamp("2024-01-01T00:03:00Z"))
    assert result.timestamps.tolist() == source.timestamps.tolist()
    assert diagnostic["empty_bins"] == 1
    indices = capped_indices(10**12, 32)
    assert len(indices) == len(set(indices)) == 32
    assert indices[0] == 0 and indices[-1] == 10**12 - 1


@pytest.fixture
def unified(tmp_path, monkeypatch):
    data_dir, job_dir = tmp_path / "data", tmp_path / "private"
    data_dir.mkdir()
    job_dir.mkdir()
    source = tmp_path / "source.csv"
    stamps = pd.DatetimeIndex(np.concatenate([
        pd.date_range(month, periods=240, freq="min").values
        for month in pd.date_range("2020-01-01", periods=40, freq="MS")]))
    source.write_text("Date,Time,Open,High,Low,Close,Volume\n" + "".join(
        f"{stamp:%Y.%m.%d},{stamp:%H:%M},2000,2002,1999,2001,0\n" for stamp in stamps))
    published = publish_qdm_csv(source, data_dir)
    settings = validate_settings({"source_file_id": published["file_id"], "lookback": 16, "horizon": 2,
                                  "batch_size": 5, "windows_per_timeframe": 32, "evaluation_origins_per_timeframe": 2,
                                  "validation_windows_per_timeframe": 32,
                                  "train_end": "2021-12-31T23:59:59Z", "validation_end": "2022-08-31T23:59:59Z",
                                  "test_end": "2023-04-30T23:59:59Z"})
    import kronos_ops.training_data as module
    calls = []
    original = module.load_managed_ohlc
    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "load_managed_ohlc", counted)
    manifest = curate_data(data_dir, job_dir, "a" * 32, settings, source_contract())
    assert len(calls) == 1
    config = SimpleNamespace(multitimeframe_manifest=manifest, multitimeframe_root=str(job_dir),
                             data_path=str(job_dir / "data.json"), seed=settings["seed"], windows_per_timeframe=32,
                             lookback_window=16, predict_window=2, clip=5.0, batch_size=5, num_workers=0)
    return data_dir, job_dir, manifest, config


def test_all_nine_frames_fit_isolation_and_frozen_provenance(unified):
    data_dir, job_dir, manifest, config = unified
    assert manifest["timeframes"] == list(TIMEFRAME_NAMES)
    assert set(verify_data(data_dir, job_dir, manifest)) == set(TIMEFRAME_NAMES)
    for name, frame in manifest["frames"].items():
        fit = pd.read_csv(job_dir / frame["fit_file"])
        assert list(fit) == ["timestamps", "open", "high", "low", "close"]
        assert pd.to_datetime(fit.timestamps, utc=True).max() <= pd.Timestamp(manifest["sampling"]["validation_end"])
        assert len(frame["evaluation_origins"]) <= 2
        assert frame["evaluation_eligible_origins"] >= len(frame["evaluation_origins"])
        metadata = json.loads((data_dir / frame["file_id"]).with_name("provenance.json").read_text())
        assert metadata["parent_identity"] == manifest["identity"]
        identity = metadata.pop("identity")
        assert json_digest(metadata) == identity
        assert all(metadata[key] == value for key, value in frame.items())
    monthly = manifest["frames"]["MN1"]
    assert monthly["lookback"] == 12
    assert monthly["contract"]["bar_interval"] == "calendar_month"
    assert monthly["sampling"]["train_replay_windows"] == 0
    assert monthly["sampling"]["train_windows_per_epoch"] == monthly["sampling"]["train_unique_windows"]
    assert manifest["schema_version"] == metadata["schema_version"] == 3
    assert manifest["validation_cohort"] == build_validation_cohort(manifest)


def test_capped_quota_homogeneous_batches_causal_unique_validation_and_resume_identity(unified):
    _, job_dir, manifest, config = unified
    train_loader, val_loader, train, val, sampler, _ = create_dataloaders(config)
    assert train.frames is val.frames
    observed = Counter()
    for x, stamps, mask in train_loader:
        ids = torch.unique(stamps[:, :, -1])
        assert len(ids) == 1
        name = TIMEFRAME_NAMES[int(ids.item())]
        observed[name] += len(x)
        assert torch.count_nonzero(x[:, :, 4:]) == 0
        assert (~mask[:, 1:]).sum().item() == len(x) * 2
        assert x.shape[1] == manifest["frames"][name]["lookback"] + 2
    assert observed == Counter({name: frame["sampling"]["train_windows_per_epoch"]
                                for name, frame in manifest["frames"].items()})
    first = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != first
    sampler.set_epoch(0)
    assert list(sampler) == first
    for name in train.names:
        starts = [train.window_start(name, index) for index in range(train.counts[name])]
        assert len(set(starts)) == manifest["frames"][name]["sampling"]["train_sampled_unique_windows"]
        train.set_epoch_seed(10000)
        changed = [train.window_start(name, index) for index in range(train.counts[name])]
        train.set_epoch_seed(0)
        assert [train.window_start(name, index) for index in range(train.counts[name])] == starts
        # Different epochs may coincide in narrow strata; quotas and exact
        # reproducibility are guaranteed, not pairwise-distinct epoch samples.
        assert len(set(changed)) == manifest["frames"][name]["sampling"]["train_sampled_unique_windows"]
        assert min(changed) >= 0
        assert max(changed) < manifest["frames"][name]["sampling"]["train_unique_windows"]
        train.set_epoch_seed(10000)
        assert [train.window_start(name, index) for index in range(train.counts[name])] == changed
        train.set_epoch_seed(0)
        labels = []
        for index in range(val.counts[name]):
            start = val.window_start(name, index)
            spec = manifest["frames"][name]
            labels.extend(range(start + spec["lookback"], start + spec["lookback"] + 2))
        assert len(labels) == len(set(labels))
        assert min(labels) >= manifest["frames"][name]["split_counts"]["train"]
    assert train.source_digest == file_digest(job_dir / "data.json")
    assert train.cohort_identity != val.cohort_identity
    assert val.cohort_identity == manifest["validation_cohort"]["identity"]
    for x, stamps, mask in val_loader:
        assert torch.unique(stamps[:, :, -1]).numel() == 1
        assert (~mask[:, 1:]).sum().item() == len(x) * 2
    path = job_dir / manifest["frames"]["M1"]["fit_file"]
    original = path.read_text()
    changed = original.replace(",2000.0,", ",2000.5,", 1)
    assert changed != original
    path.write_text(changed)
    # The altered OHLC remains valid; refusal must come from the frozen digest,
    # not an accidentally malformed numeric fixture.
    unpinned = load_managed_ohlc(path, manifest["frames"]["M1"]["contract"])
    assert unpinned.open.iloc[0] == 2000.5
    assert unpinned.attrs["validation_manifest"]["sha256"] != manifest["frames"]["M1"]["fit_sha256"]
    with pytest.raises(ValueError):
        create_dataloaders(config)


def test_distributed_homogeneous_padding_never_duplicates_owned_labels(unified):
    *_, config = unified
    _, _, train, val, _, _ = create_dataloaders(config)
    for dataset in (train, val):
        schedules = [list(HomogeneousBatchSampler(dataset, 5, rank=rank, world_size=4)) for rank in range(4)]
        assert len({len(schedule) for schedule in schedules}) == 1
        seen = []
        for steps in zip(*schedules):
            assert len({entry[0] for batch in steps for entry in batch}) == 1
            for batch in steps:
                for tf, index, padding in batch:
                    if padding:
                        assert dataset[(tf, index, padding)][2].all()
                    else:
                        seen.append((tf, index))
        assert len(seen) == len(set(seen)) == len(dataset)



def freeze_changed_policy(job_dir, config, **changes):
    manifest = config.multitimeframe_manifest
    manifest["sampling"].update(changes)
    for spec in manifest["frames"].values():
        spec["sampling"] = expected_window_counts(spec, manifest["sampling"], manifest["schema_version"])
    if manifest["schema_version"] == 3:
        manifest["validation_cohort"] = build_validation_cohort(manifest)
    manifest.pop("identity", None)
    manifest["identity"] = json_digest(manifest)
    atomic_json(job_dir / "data.json", manifest)
    for key in ("seed", "windows_per_timeframe"):
        setattr(config, key, manifest["sampling"][key])


def legacy_schema2(job_dir, config):
    """Freeze the old equal-quota policy for genuine historical resume coverage."""
    manifest = config.multitimeframe_manifest
    manifest["schema_version"] = 2
    manifest.pop("validation_cohort")
    manifest.pop("overlap_policy")
    for key in ("max_replays_per_window", "validation_windows_per_timeframe", "validation_origins_per_timeframe"):
        manifest["sampling"].pop(key)
    manifest["sampling"]["policy"] = ("balanced-stratified-cyclic-v1; homogeneous batches; "
                                       "unique horizon-stride validation; macro validation")
    freeze_changed_policy(job_dir, config)


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_replay_cap_counts_and_ddp_padding_follow_actual_draws(unified, cap):
    _, job_dir, manifest, config = unified
    freeze_changed_policy(job_dir, config, max_replays_per_window=cap)
    _, _, train, _, sampler, _ = create_dataloaders(config)
    for name in train.names:
        spec = manifest["frames"][name]["sampling"]
        expected = min(config.windows_per_timeframe, cap * spec["train_unique_windows"])
        assert train.counts[name] == expected
        for epoch in (0, 1, 20):
            train.set_epoch_seed(epoch * EPOCH_SEED_STRIDE)
            starts = Counter(train.window_start(name, index) for index in range(expected))
            assert max(starts.values()) <= cap
            assert len(starts) == spec["train_sampled_unique_windows"]
            assert sum(starts.values()) - len(starts) == spec["train_replay_windows"]
    assert len(list(sampler)) == len(sampler)
    schedules = [list(HomogeneousBatchSampler(train, 5, rank=rank, world_size=4)) for rank in range(4)]
    owned = Counter(train.names[tf] for schedule in schedules for batch in schedule for tf, _, pad in batch if not pad)
    assert owned == Counter(train.counts)


def test_stratified_rotation_visits_each_position_before_repeating_under_trainer_contract(unified):
    *_, config = unified
    _, _, train, _, _, _ = create_dataloaders(config)
    narrow = 0
    for name in train.names:
        count = train.manifest["frames"][name]["sampling"]["train_unique_windows"]
        draws = train.counts[name]
        for index in range(draws):
            left, right = index * count // draws, (index + 1) * count // draws
            narrow += right - left == 2
            visited = []
            for epoch in range(right - left):
                # The exact trainer expression; ordinal epochs would also pass, strides must not alias.
                train.set_epoch_seed(epoch * EPOCH_SEED_STRIDE)
                visited.append(train.window_start(name, index))
            assert set(visited) == set(range(left, right))
            train.set_epoch_seed((right - left) * EPOCH_SEED_STRIDE)
            assert train.window_start(name, index) == visited[0]
    # Width-two strata are exactly the ones a raw multiple of 10000 aliased.
    assert narrow > 0
    with pytest.raises(ValueError, match="EPOCH_SEED_STRIDE"):
        train.set_epoch_seed(1)
    train.set_epoch_seed(0)


@pytest.mark.parametrize("change", [
    {"windows_per_timeframe": 64}, {"max_replays_per_window": 4}, {"seed": 999},
    {"learning_rate": 1e-4}, {"windows_per_timeframe": 64, "max_replays_per_window": 2, "seed": 8, "learning_rate": 1e-5},
])
def test_independent_validation_cohort_survives_training_changes(unified, tmp_path, change):
    data_dir, _, manifest, config = unified
    _, _, _, original, _, _ = create_dataloaders(config)
    job_dir = tmp_path / "second"
    job_dir.mkdir()
    policy = manifest["sampling"]
    chosen = validate_settings(dict(
        source_file_id=manifest["source_file_id"], timeframes=manifest["timeframes"],
        lookback=policy["requested_lookback"], horizon=policy["horizon"],
        train_end=policy["train_end"], validation_end=policy["validation_end"], test_end=policy["test_end"],
        windows_per_timeframe=policy["windows_per_timeframe"], validation_windows_per_timeframe=32,
        evaluation_origins_per_timeframe=2))
    chosen.update(change)
    second = curate_data(data_dir, job_dir, "d" * 32, validate_settings(chosen), source_contract())
    changed = copy.copy(config)
    changed.multitimeframe_root = str(job_dir)
    changed.multitimeframe_manifest = second
    changed.seed = chosen["seed"]
    changed.windows_per_timeframe = chosen["windows_per_timeframe"]
    _, _, _, validation, _, _ = create_dataloaders(changed)
    assert manifest["validation_cohort"] == second["validation_cohort"]
    assert original.cohort_identity == validation.cohort_identity
    assert original.counts == validation.counts
    for name in original.names:
        assert [original.window_start(name, i) for i in range(original.counts[name])] == [
            validation.window_start(name, i) for i in range(validation.counts[name])]


@pytest.mark.parametrize("change", [
    {"validation_windows_per_timeframe": 1},
    {"validation_origins_per_timeframe": 33},
])
def test_validation_budget_changes_only_its_frozen_cohort(unified, change):
    _, job_dir, manifest, config = unified
    original_identity = manifest["validation_cohort"]["identity"]
    original_train = {name: spec["sampling"]["train_windows_per_epoch"] for name, spec in manifest["frames"].items()}
    freeze_changed_policy(job_dir, config, **change)
    _, _, train, val, _, _ = create_dataloaders(config)
    assert manifest["validation_cohort"]["identity"] != original_identity
    assert train.counts == original_train
    if "validation_windows_per_timeframe" in change:
        assert set(val.counts.values()) == {1}
    else:
        assert all(len(frame["forecast_origins"]) <= 33 for frame in manifest["validation_cohort"]["frames"].values())
        assert any(len(frame["forecast_origins"]) == 33 for frame in manifest["validation_cohort"]["frames"].values())


def test_validation_cohort_targets_only_validation_and_never_test(unified):
    _, _, manifest, config = unified
    _, _, _, val, _, _ = create_dataloaders(config)
    for tf, name in enumerate(val.names):
        frame = manifest["frames"][name]
        cohort = manifest["validation_cohort"]["frames"][name]
        start, end = cohort["train_rows"], cohort["train_rows"] + cohort["validation_rows"]
        assert cohort["forecast_origins"]
        assert len(cohort["forecast_origins"]) <= manifest["sampling"]["validation_origins_per_timeframe"] == 256
        assert manifest["validation_cohort"]["schema"] == 2 and manifest["sampling"]["validation_policy"] == "paired-v2"
        for origin in cohort["forecast_origins"]:
            assert start <= origin + 1 <= origin + frame["horizon"] < end
            assert (origin + 1 - start) % frame["horizon"] == 0
        labels = []
        for i in range(val.counts[name]):
            window_start = val.window_start(name, i)
            _, _, mask = val[(tf, i, False)]
            assert mask[:frame["lookback"]].all()
            assert not mask[frame["lookback"]:].any()
            labels.extend(range(window_start + frame["lookback"], window_start + len(mask)))
        assert len(labels) == len(set(labels))
        assert min(labels) >= start and max(labels) < end


@pytest.mark.parametrize("tamper", ["cohort_identity", "origin", "ce_count", "replay_count", "fit_hash"])
def test_recomputed_manifest_hash_cannot_hide_invalid_cohort(unified, tamper):
    _, job_dir, manifest, config = unified
    frame = manifest["frames"]["M1"]
    cohort = manifest["validation_cohort"]
    if tamper == "cohort_identity":
        cohort["identity"] = "0" * 64
    elif tamper == "origin":
        cohort["frames"]["M1"]["forecast_origins"][0] = frame["split_counts"]["train"] - 2
        cohort.pop("identity")
        cohort["identity"] = json_digest(cohort)
    elif tamper == "ce_count":
        frame["sampling"]["validation_sampled_windows"] += 1
    elif tamper == "replay_count":
        frame["sampling"]["train_replay_windows"] += 1
    else:
        frame["fit_sha256"] = "0" * 64
        manifest["validation_cohort"] = build_validation_cohort(manifest)
    manifest.pop("identity")
    manifest["identity"] = json_digest(manifest)
    atomic_json(job_dir / "data.json", manifest)
    with pytest.raises(ValueError):
        load_frozen_frames(config)


def test_schema2_sampling_and_validation_identity_remain_frozen(unified):
    _, job_dir, manifest, config = unified
    legacy_schema2(job_dir, config)
    _, _, train, val, _, _ = create_dataloaders(config)
    assert train.counts == {name: config.windows_per_timeframe for name in TIMEFRAME_NAMES}
    assert manifest["frames"]["MN1"]["sampling"]["train_replay_windows"] > 0
    assert val.cohort_identity == json_digest({"manifest": manifest, "kind": "val",
        "registry": dict(TIMEFRAME_IDS), "clip": config.clip,
        "mask_policy": "only forecast target rows; horizon-stride unique validation v1"})
    import math
    import random
    for epoch in (0, 1, 7):
        train.set_epoch_seed(epoch)
        for name in train.names:
            count = manifest["frames"][name]["sampling"]["train_unique_windows"]
            rng = random.Random(config.seed + epoch * 1000003 + TIMEFRAME_IDS[name] * 10007)
            offset = rng.randrange(count)
            if count < config.windows_per_timeframe:
                stride = rng.randrange(1, count + 1)
                while math.gcd(stride, count) != 1:
                    stride = stride % count + 1
            for index in range(config.windows_per_timeframe):
                if count >= config.windows_per_timeframe:
                    left = index * count // config.windows_per_timeframe
                    right = (index + 1) * count // config.windows_per_timeframe
                    expected = left + (offset + index * 104729) % (right - left)
                else:
                    expected = (offset + index * stride) % count
                assert train.window_start(name, index) == expected

def test_sparse_selected_monthly_frame_fails_explicitly(tmp_path, monkeypatch):
    from kronos_ops import training_data as module
    source = bars(pd.date_range("2024-01-01T00:01:00Z", periods=120, freq="min"))
    monkeypatch.setattr(module, "_tick_minutes", lambda *_: (source, {"sha256": "a" * 64}))
    chosen = validate_settings({"source": "tick", "source_file_id": "fixture", "timeframes": ["MN1"],
                                "train_end": "2024-01-01T00:30:00Z", "validation_end": "2024-01-01T01:00:00Z",
                                "test_end": "2024-01-01T02:00:00Z"})
    with pytest.raises(ValueError, match="MN1: insufficient observed bars"):
        curate_data(tmp_path, tmp_path, "b" * 32, chosen, source_contract())


def test_chunked_reader_checks_hash_order_ohlc_and_month_boundaries(tmp_path):
    path = tmp_path / "bars.csv"
    frame = bars(pd.date_range("2024-01-01T00:01:00Z", periods=7, freq="min"))
    frame.to_csv(path, index=False)
    contract = dict(source_contract(), bar_timestamp="close", expected_sha256=file_digest(path))
    actual = load_managed_ohlc(path, contract, chunksize=2)
    assert actual.timestamps.tolist() == frame.timestamps.tolist()
    assert actual.attrs["validation_manifest"]["sha256"] == contract["expected_sha256"]
    frame.iloc[[0, 1, 0, 3, 4, 5, 6]].to_csv(path, index=False)
    with pytest.raises(ValueError, match="strictly increasing"):
        load_managed_ohlc(path, contract, chunksize=2)
    frame.to_csv(path, index=False)
    monthly = dict(contract, bar_interval="calendar_month")
    with pytest.raises(ValueError, match="month-start"):
        load_managed_ohlc(path, monthly, chunksize=2)


def test_historical_schema1_verification_remains_readable(tmp_path):
    data, job = tmp_path / "data", tmp_path / "job"
    data.mkdir()
    job.mkdir()
    (data / "bars.csv").write_text("old public bytes")
    (job / "fit.csv").write_text("old fit bytes")
    manifest = {"schema_version": 1, "file_id": "bars.csv", "sha256": file_digest(data / "bars.csv"),
                "fit_sha256": file_digest(job / "fit.csv")}
    manifest["identity"] = json_digest(manifest)
    assert verify_data(data, job, manifest) == data / "bars.csv"


def test_macro_model_selection_weights_timeframes_not_dense_sample_counts():
    from finetune_csv.multitimeframe import macro_validation
    macro, losses = macro_validation({"M1": (1000.0, 1000), "MN1": (18.0, 2)})
    assert losses == {"M1": 1.0, "MN1": 9.0}
    assert macro == 5.0
    with pytest.raises(ValueError):
        macro_validation({"M1": (1000.0, 1000), "MN1": (0.0, 0)})
    with pytest.raises(ValueError):
        macro_validation({"M1": (float("nan"), 1000), "MN1": (18.0, 2)})


def test_weekly_effective_context_caps_requested_maximum_at_52(tmp_path, monkeypatch):
    from kronos_ops import training_data as module
    source = bars(pd.date_range("2019-01-07T00:01:00Z", periods=106, freq="7D"))
    monkeypatch.setattr(module, "_tick_minutes", lambda *_: (source, {"sha256": "a" * 64}))
    chosen = validate_settings({"source": "tick", "source_file_id": "fixture", "timeframes": ["W1"],
                                "lookback": 128, "horizon": 2, "windows_per_timeframe": 32,
                                "train_end": "2020-06-01T00:00:00Z",
                                "validation_end": "2020-10-01T00:00:00Z",
                                "test_end": "2021-01-01T00:00:00Z"})
    manifest = curate_data(tmp_path, tmp_path, "c" * 32, chosen, source_contract())
    assert manifest["sampling"]["requested_lookback"] == 128
    assert manifest["frames"]["W1"]["lookback"] == 52


@pytest.mark.parametrize("count", [1, 4095, 4096, 4097, 8192, 8193])
def test_public_byte_index_binds_exact_rows_offsets_and_window_boundaries(tmp_path, count):
    from bisect import bisect_right
    from kronos_ops.training_data import scan_public_csv
    frame = bars(pd.date_range("2024-01-01T00:01:00Z", periods=count, freq="min"))
    # The block boundary crosses a real gap: no index timestamp may be inferred.
    if count > 4096:
        frame.loc[4096:, "timestamps"] += pd.Timedelta(days=9)
    path = tmp_path / "bars.csv"
    frame.to_csv(path, index=False)
    metadata = scan_public_csv(path)
    summary, index = metadata["summary"], metadata["byte_index"]
    payload = path.read_bytes()
    lines = payload.splitlines(keepends=True)
    assert metadata["sha256"] == file_digest(path)
    assert summary == {
        "rows": count, "columns": ["timestamps", "open", "high", "low", "close"],
        "start_date": lines[1].split(b",", 1)[0].decode("ascii"),
        "end_date": lines[-1].split(b",", 1)[0].decode("ascii"),
        "price_range": {"min": 1999.0, "max": float(count + 2001)},
        "prediction_columns": ["open", "high", "low", "close"],
    }
    assert index["stride"] == 4096
    assert index["header_bytes"] == len(lines[0])
    assert index["file_bytes"] == len(payload)
    assert [record["row"] for record in index["records"]] == list(range(0, count, 4096))
    for record in index["records"]:
        assert record["offset"] == sum(len(line) for line in lines[:record["row"] + 1])
        assert record["timestamp"] == lines[record["row"] + 1].split(b",", 1)[0].decode("ascii")
        with path.open("rb") as stream:
            stream.seek(record["offset"])
            assert stream.readline() == lines[record["row"] + 1]
    records = index["records"]
    block_rows = [record["row"] for record in records]
    for start in sorted({0, max(0, count - 3), min(count - 1, 4095), min(count - 1, 4096)}):
        block = records[bisect_right(block_rows, start) - 1]
        length = min(3, count - start)
        with path.open("rb") as stream:
            stream.seek(block["offset"])
            for _ in range(start - block["row"]):
                stream.readline()
            selected = [stream.readline() for _ in range(length)]
        assert selected == lines[start + 1:start + 1 + length]


def test_public_metadata_rejects_empty_or_noncanonical_csv(tmp_path):
    from kronos_ops.training_data import scan_public_csv
    path = tmp_path / "bars.csv"
    path.write_text("timestamps,open,high,low,close\n")
    with pytest.raises(ValueError, match="contain bars"):
        scan_public_csv(path)
    path.write_text("timestamps,open,high,low,close\n2024-01-01 00:01:00+00:00,2000,2001,1999,nan\n")
    with pytest.raises(ValueError, match="invalid OHLC"):
        scan_public_csv(path)


@pytest.mark.parametrize("chunk_size", [1, 7, 64])
def test_public_metadata_preserves_rows_split_across_verified_chunks(tmp_path, monkeypatch, chunk_size):
    from kronos_ops import training_data as module
    from kronos_ops.local_io import scan_regular_file_nofollow
    frame = bars(pd.date_range("2024-01-01T00:01:00Z", periods=17, freq="min"))
    path = tmp_path / "bars.csv"
    payload = frame.to_csv(index=False).encode("ascii").replace(b"\n", b"\r\n").removesuffix(b"\r\n")
    path.write_bytes(payload)
    monkeypatch.setattr(module, "scan_regular_file_nofollow",
                        lambda path, consume: scan_regular_file_nofollow(path, consume, chunk_size=chunk_size))
    metadata = module.scan_public_csv(path)
    assert metadata["sha256"] == file_digest(path)
    assert metadata["summary"]["rows"] == 17
    assert metadata["summary"]["end_date"] == payload.split(b"\r\n")[-1].split(b",", 1)[0].decode("ascii")
    assert metadata["byte_index"]["file_bytes"] == len(payload)
    assert metadata["byte_index"]["header_bytes"] == len(payload.split(b"\r\n", 1)[0]) + 2
    assert metadata["byte_index"]["records"][0]["offset"] == metadata["byte_index"]["header_bytes"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Unified optimizer recovery requires real CUDA")
def test_actual_unified_conditioned_lora_training_resumes_exactly_on_cuda(unified, tmp_path, monkeypatch):
    import copy
    import logging
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from finetune.utils.exact_resume import read_checkpoint_manifest, rng_state
    from finetune_csv.finetune_base_model import train_model
    from model import Kronos
    from tests.test_core_numerics import tiny_pair
    from tests.test_training_resume import assert_equal, seed

    _, job_dir, manifest, dataset_config = unified
    legacy_schema2(job_dir, dataset_config)
    config = copy.deepcopy(dataset_config)
    config.batch_size = 32
    config.basemodel_epochs = 2
    config.predictor_learning_rate = 0.001
    config.adam_beta1 = 0.9
    config.adam_beta2 = 0.95
    config.adam_weight_decay = 0.01
    config.adapter_rank = 2
    config.adapter_alpha = 2.0
    config.log_interval = 10000
    config.checkpoint_interval = 0
    config.stop_after_step = 0
    config.resume_from = None
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    logger = logging.getLogger("unified-exact-resume-regression")
    loader, _, train_dataset, val_dataset, _, _ = create_dataloaders(config)
    steps_per_epoch = len(loader)
    assert steps_per_epoch == len(TIMEFRAME_NAMES)
    assert train_dataset.names == val_dataset.names == TIMEFRAME_NAMES
    fit_digests = {name: file_digest(job_dir / frame["fit_file"]) for name, frame in manifest["frames"].items()}
    assert fit_digests == {name: frame["fit_sha256"] for name, frame in manifest["frames"].items()}

    def fresh_pair(settings):
        seed()
        # Genuine tokenizer/model, stochastic model forward and trainable LoRA;
        # no downloads, alternate training loop or CPU optimizer fallback.
        model, tokenizer = tiny_pair(dropout=0.1, device="cuda")
        model.configure_timeframes(settings.multitimeframe_manifest["timeframes"])
        return model, tokenizer

    def run(output, *, resume=None, stop=0):
        settings = copy.deepcopy(config)
        settings.resume_from = str(resume) if resume is not None else None
        settings.stop_after_step = stop
        model, tokenizer = fresh_pair(settings)
        events, observed_timeframes = [], []

        def observe(module, arguments):
            stamps = arguments[2]
            identities = torch.unique(stamps[:, :, -1])
            assert identities.numel() == 1
            if module.training:
                observed_timeframes.append(int(identities.item()))

        hook = model.register_forward_pre_hook(observe)
        try:
            with sdpa_kernel(SDPBackend.MATH):
                best = train_model(model, tokenizer, torch.device("cuda"), settings, str(output), logger,
                                   progress_callback=events.append)
        finally:
            hook.remove()
        final_rng = rng_state()
        checkpoint, checkpoint_manifest = read_checkpoint_manifest(output / "resume")
        state = torch.load(checkpoint / "rank-0.pt", map_location="cpu", weights_only=True)
        assert_equal(state["rng"], final_rng)
        assert_equal(state["model"], {name: value.detach().cpu() for name, value in model.state_dict().items()})
        assert model.timeframes == TIMEFRAME_NAMES
        assert model._adapter_lineage["rank"] == 2
        assert any(value.abs().sum().item() > 0 for name, value in model.state_dict().items() if name.endswith(".b"))
        assert model.timeframe_embedding.weight.abs().sum().item() > 0
        return {"best": best, "state": state, "manifest": checkpoint_manifest, "checkpoint": checkpoint,
                "events": events, "timeframes": observed_timeframes, "rng": final_rng, "output": output}

    full = run(tmp_path / "uninterrupted")
    stop_step = steps_per_epoch + 4
    paused = run(tmp_path / "paused", stop=stop_step)
    assert paused["state"]["cursor"] == {"epoch": 1, "batch": 4, "step": stop_step}
    assert paused["manifest"]["best_artifacts"]
    assert paused["state"]["best"] is not None
    resumed = run(tmp_path / "resumed", resume=paused["checkpoint"])
    expected_cursor = {"epoch": 2, "batch": 0, "step": 2 * steps_per_epoch}
    assert full["state"]["cursor"] == resumed["state"]["cursor"] == expected_cursor
    for key in ("model", "optimizer", "scheduler", "rng", "cursor", "best", "metrics", "identity_sha256"):
        assert_equal(full["state"][key], resumed["state"][key])
    assert_equal(full["rng"], resumed["rng"])
    assert full["manifest"]["identity"] == resumed["manifest"]["identity"]
    assert full["manifest"]["best_artifacts"] == resumed["manifest"]["best_artifacts"]
    assert paused["timeframes"] + resumed["timeframes"] == full["timeframes"]
    assert Counter(full["timeframes"]) == Counter({TIMEFRAME_IDS[name]: 2 for name in TIMEFRAME_NAMES})
    saved_identity = full["manifest"]["identity"]
    assert saved_identity["config"]["multitimeframe_manifest"] == manifest
    assert saved_identity["datasets"] == [
        {"source_sha256": train_dataset.source_digest, "cohort": train_dataset.cohort_identity, "samples": len(train_dataset)},
        {"source_sha256": val_dataset.source_digest, "cohort": val_dataset.cohort_identity, "samples": len(val_dataset)},
    ]
    epoch_events = [event for event in full["events"] if event["epoch_end"]]
    assert len(epoch_events) == 2
    validation_losses = []
    for event in epoch_events:
        metrics = event["metrics"]
        assert set(metrics["validation_loss_by_timeframe"]) == set(TIMEFRAME_NAMES)
        macro = sum(metrics["validation_loss_by_timeframe"].values()) / len(TIMEFRAME_NAMES)
        assert metrics["validation_loss"] == macro
        validation_losses.append(macro)
    assert full["best"] == resumed["best"] == full["state"]["best"] == min(validation_losses)
    for result in (full, paused, resumed):
        assert result["manifest"]["best_artifacts"] == {
            path.name: file_digest(path) for path in (result["output"] / "best_model").iterdir() if path.is_file()
        }
    # Selected exports, rather than only final in-memory training weights, must
    # also agree and retain all nine conditioning identities after reload.
    selected_full = Kronos.from_pretrained(full["output"] / "best_model")
    selected_resumed = Kronos.from_pretrained(resumed["output"] / "best_model")
    assert selected_full.timeframes == selected_resumed.timeframes == TIMEFRAME_NAMES
    assert_equal(selected_full.state_dict(), selected_resumed.state_dict())

    # Even a self-consistent, rehashed registry reorder cannot reuse the old
    # resume stream. Fit tampering is separately tested above with valid OHLC.
    changed = copy.deepcopy(manifest)
    changed["timeframes"] = list(reversed(changed["timeframes"]))
    changed.pop("identity")
    changed["identity"] = json_digest(changed)
    bad_config = copy.deepcopy(config)
    bad_config.multitimeframe_manifest = changed
    bad_config.resume_from = str(paused["checkpoint"])
    atomic_json(job_dir / "data.json", changed)
    try:
        _, _, changed_train, _, _, _ = create_dataloaders(bad_config)
        assert changed_train.cohort_identity != train_dataset.cohort_identity
        model, tokenizer = fresh_pair(bad_config)
        forwards = []
        hook = model.register_forward_pre_hook(lambda *_: forwards.append(True))
        try:
            with pytest.raises(ValueError, match="identity mismatch"):
                with sdpa_kernel(SDPBackend.MATH):
                    train_model(model, tokenizer, torch.device("cuda"), bad_config,
                                str(tmp_path / "rejected-registry"), logger)
        finally:
            hook.remove()
        assert not forwards
    finally:
        atomic_json(job_dir / "data.json", manifest)
    assert fit_digests == {name: file_digest(job_dir / frame["fit_file"]) for name, frame in manifest["frames"].items()}
