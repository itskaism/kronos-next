from __future__ import annotations

import torch

import model.kronos as kronos_module
from model.kronos import sample_from_logits, top_k_top_p_filtering


def _finite_mask(values: torch.Tensor) -> list[list[bool]]:
    return torch.isfinite(values).tolist()


def test_disabled_filters_preserve_values_with_independent_storage() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]], dtype=torch.float64)
    original = logits.clone()
    original_version = logits._version

    filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

    torch.testing.assert_close(filtered, original)
    torch.testing.assert_close(logits, original)
    assert logits._version == original_version
    assert filtered.shape == logits.shape
    assert filtered.dtype == logits.dtype
    assert filtered.device == logits.device
    assert filtered.data_ptr() != logits.data_ptr()


def test_none_filters_are_disabled_filters() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])

    disabled = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)
    optional = top_k_top_p_filtering(logits, top_k=None, top_p=None)

    torch.testing.assert_close(optional, disabled)
    assert optional.data_ptr() != logits.data_ptr()


def test_top_k_only_masks_values_below_the_kth_threshold() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])

    filtered = top_k_top_p_filtering(
        logits,
        top_k=2,
        top_p=1.0,
        filter_value=-123.0,
    )

    torch.testing.assert_close(
        filtered,
        torch.tensor([[4.0, 3.0, -123.0, -123.0]]),
    )


def test_top_p_only_accepts_none_top_k() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])

    filtered = top_k_top_p_filtering(logits, top_k=None, top_p=0.8)

    assert _finite_mask(filtered) == [[True, True, False, False]]


def test_top_p_only_sampling_reaches_the_filter_with_none_top_k(monkeypatch) -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    original = logits.clone()
    observed = {}
    production_filter = kronos_module.top_k_top_p_filtering

    def recording_filter(values, **kwargs):
        filtered = production_filter(values, **kwargs)
        observed.update(
            top_k=kwargs["top_k"],
            top_p=kwargs["top_p"],
            finite_mask=_finite_mask(filtered),
        )
        return filtered

    monkeypatch.setattr(kronos_module, "top_k_top_p_filtering", recording_filter)

    sampled = kronos_module.sample_from_logits(
        logits,
        top_k=None,
        top_p=0.8,
        sample_logits=False,
    )

    assert sampled.tolist() == [[0]]
    assert sampled.shape == (1, 1)
    assert observed == {
        "top_k": 0,
        "top_p": 0.8,
        "finite_mask": [[True, True, False, False]],
    }
    torch.testing.assert_close(logits, original)


def test_top_k_and_top_p_compose_on_the_same_result() -> None:
    logits = torch.tensor([[-2.0, -1.0, 0.0, 1.0]])

    top_k_only = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)
    composed = top_k_top_p_filtering(logits, top_k=2, top_p=0.7)

    assert torch.isfinite(top_k_only).sum().item() == 2
    assert torch.isfinite(composed).sum().item() == 1
    assert _finite_mask(composed) == [[False, False, False, True]]


def test_filtering_is_independent_for_each_batch_row() -> None:
    logits = torch.tensor(
        [
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 3.0, 4.0],
        ]
    )

    filtered = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)

    assert _finite_mask(filtered) == [
        [True, True, False, False],
        [False, False, True, True],
    ]


def test_top_p_preserves_the_minimum_token_contract() -> None:
    logits = torch.tensor([[8.0, 4.0, 2.0, 1.0]])

    filtered = top_k_top_p_filtering(
        logits,
        top_k=0,
        top_p=0.1,
        min_tokens_to_keep=2,
    )

    assert torch.isfinite(filtered).sum().item() >= 2


def test_active_filters_do_not_mutate_caller_owned_logits() -> None:
    logits = torch.tensor([[5.0, 4.0, 3.0, 0.0]])
    original = logits.clone()
    original_version = logits._version

    filtered = top_k_top_p_filtering(logits, top_k=3, top_p=0.8)

    torch.testing.assert_close(logits, original)
    assert logits._version == original_version
    assert filtered.data_ptr() != logits.data_ptr()


def test_greedy_sampling_accepts_disabled_optional_filters() -> None:
    logits = torch.tensor([[1.0, 4.0, 2.0]])
    original = logits.clone()

    sampled = sample_from_logits(
        logits,
        top_k=None,
        top_p=None,
        sample_logits=False,
    )

    assert sampled.tolist() == [[1]]
    assert sampled.shape == (1, 1)
    torch.testing.assert_close(logits, original)


def test_seeded_multinomial_is_repeatable_with_active_filters() -> None:
    logits = torch.tensor(
        [
            [5.0, 4.0, 0.0, -1.0],
            [4.0, 5.0, -1.0, 0.0],
        ]
    )

    torch.manual_seed(123)
    first = sample_from_logits(logits, top_k=2, top_p=1.0)
    torch.manual_seed(123)
    second = sample_from_logits(logits, top_k=2, top_p=1.0)

    assert first.shape == (2, 1)
    assert torch.equal(first, second)
    assert all(index in {0, 1} for index in first.flatten().tolist())
