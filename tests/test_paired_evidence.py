import copy

import numpy as np
import pandas as pd
import pytest

from kronos_ops.paired_evidence import make_block_bootstrap_plan, paired_bootstrap_compare


def times(start="2024-01-01", rows=30):
    origins = pd.date_range(start, periods=rows, freq="D", tz="UTC")
    return origins, origins + pd.Timedelta(hours=3)


def test_paired_common_draws_preserve_exact_constant_differences():
    origins, ends = times()
    plan = make_block_bootstrap_plan(origins, ends, seed=19, resamples=100)
    assert plan == make_block_bootstrap_plan(origins, ends, seed=19, resamples=100)
    loss = np.arange(30.)
    result = paired_bootstrap_compare({"base": loss, "a": loss + 2, "b": loss + 2}, plan, baseline="base")
    assert result["reports"]["a"]["difference_interval"] == [2., 2.]
    assert result["reports"]["a"]["draw_means_hash"] == result["reports"]["b"]["draw_means_hash"]
    assert result["reports"]["base"]["difference_interval"] == [0., 0.]
    assert result["multiplicity_adjusted"] is False


def test_blocks_span_observed_horizon_and_never_wrap():
    origins, _ = times()
    ends = origins + pd.Timedelta(days=5)
    plan = make_block_bootstrap_plan(origins, ends, resamples=30)
    assert plan["label_overlap_span"] == 6 and plan["block_length"] >= 6
    starts = np.asarray(plan["starts"])
    assert starts.min() >= 0 and starts.max() + plan["block_length"] <= len(origins)
    with pytest.raises(ValueError, match="shorter than"):
        make_block_bootstrap_plan(origins, ends, resamples=30, block_length=2)
    with pytest.raises(ValueError, match="two complete"):
        make_block_bootstrap_plan(origins[:6], ends[:6], resamples=30)


def test_bootstrap_refuses_changed_plan_and_wrong_vector_lengths():
    origins, ends = times()
    plan = make_block_bootstrap_plan(origins, ends, resamples=20)
    with pytest.raises(ValueError, match="ordered origins"):
        paired_bootstrap_compare({"base": [0], "a": [1]}, plan, baseline="base")
    broken = copy.deepcopy(plan)
    broken["starts"][0][0] += 1
    with pytest.raises(ValueError, match="plan_hash mismatch"):
        paired_bootstrap_compare({"base": np.zeros(30), "a": np.ones(30)}, broken, baseline="base")
