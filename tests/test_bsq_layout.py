import pytest

import torch

from model.module import (
    BSQuantizer,
    BinarySphericalQuantizer,
    codebook_entropy,
)


def _direct_quantizer(
    *,
    input_format: str = "bchw",
    soft_entropy: bool = True,
    l2_norm: bool = True,
) -> BinarySphericalQuantizer:
    return BinarySphericalQuantizer(
        embed_dim=4,
        beta=0.25,
        gamma0=1.0,
        gamma=1.0,
        zeta=1.0,
        input_format=input_format,
        soft_entropy=soft_entropy,
        group_size=2,
        l2_norm=l2_norm,
    )


def _wrapper() -> BSQuantizer:
    return BSQuantizer(
        s1_bits=2,
        s2_bits=2,
        beta=0.25,
        gamma0=1.0,
        gamma=1.0,
        zeta=1.0,
        group_size=2,
    )


def _expected_codes(values: torch.Tensor) -> torch.Tensor:
    return torch.where(values > 0, 0.5, -0.5)


def test_codebook_entropy_backward_matches_forward_arity() -> None:
    values = torch.tensor(
        [[[-1.0, -1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]]],
        requires_grad=True,
    )
    basis = 2 ** torch.arange(3, -1, -1)

    entropy = codebook_entropy(values, basis, 4)
    entropy.backward()

    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_direct_bchw_preserves_non_square_layout_with_metrics() -> None:
    quantizer = _direct_quantizer().eval()
    values = torch.tensor(
        [
            [
                [[-2.0, 1.0, -3.0], [4.0, -5.0, 6.0]],
                [[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]],
                [[-1.0, -2.0, 3.0], [4.0, 5.0, -6.0]],
                [[1.0, 2.0, -3.0], [-4.0, -5.0, 6.0]],
            ],
            [
                [[1.0, -1.0, 2.0], [-2.0, 3.0, -3.0]],
                [[-1.0, 1.0, -2.0], [2.0, -3.0, 3.0]],
                [[1.0, 1.0, -2.0], [-2.0, 3.0, 3.0]],
                [[-1.0, -1.0, 2.0], [2.0, -3.0, -3.0]],
            ],
        ]
    )

    quantized, loss, metrics = quantizer(values)

    assert quantized.shape == values.shape == (2, 4, 2, 3)
    torch.testing.assert_close(quantized, _expected_codes(values))
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert metrics["indices"].shape == (2, 2, 3)
    assert metrics["group_indices"].shape == (2, 2, 3, 2)
    assert metrics["used_codes"].ndim == 1
    assert metrics["avg_prob"].shape == (4, 2)

    codebook_values = quantizer.get_codebook_entry(metrics["indices"])
    group_codebook_values = quantizer.get_group_codebook_entry(metrics["group_indices"])
    torch.testing.assert_close(codebook_values, quantized)
    torch.testing.assert_close(group_codebook_values, quantized)


def test_direct_bchw_metrics_encode_all_codes_before_l2_scaling() -> None:
    quantizer = _direct_quantizer().eval()
    expected_indices = torch.arange(16).reshape(1, 4, 4)
    values = quantizer.indexes_to_codes(expected_indices).permute(0, 3, 1, 2).float()

    quantized, _, metrics = quantizer(values)

    torch.testing.assert_close(metrics["indices"], expected_indices)
    torch.testing.assert_close(metrics["used_codes"], torch.arange(16))
    torch.testing.assert_close(quantizer.get_codebook_entry(metrics["indices"]), quantized)
    torch.testing.assert_close(
        quantizer.get_group_codebook_entry(metrics["group_indices"]),
        quantized,
    )

    flattened = metrics["indices"].flatten(1)
    flattened_groups = metrics["group_indices"].flatten(1, 2)
    torch.testing.assert_close(quantizer.get_codebook_entry(flattened), quantized)
    torch.testing.assert_close(
        quantizer.get_group_codebook_entry(flattened_groups),
        quantized,
    )


def test_direct_bchw_hard_entropy_returns_empirical_metrics() -> None:
    values = torch.tensor(
        [
            [
                [[-2.0, -1.0], [-3.0, -4.0]],
                [[1.0, -2.0], [-3.0, -4.0]],
                [[1.0, 2.0], [-3.0, -4.0]],
                [[1.0, 2.0], [3.0, -4.0]],
            ]
        ],
        requires_grad=True,
    )
    expected_indices = torch.tensor([[[7, 3], [1, 0]]])
    expected_avg_prob = torch.tensor(
        [[1.0, 0.0], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75]]
    )

    for l2_norm, expected_scale in ((True, 0.5), (False, 1.0)):
        quantizer = _direct_quantizer(
            soft_entropy=False,
            l2_norm=l2_norm,
        ).eval()

        quantized, loss, metrics = quantizer(values)

        torch.testing.assert_close(
            quantized,
            torch.where(values > 0, expected_scale, -expected_scale),
        )
        torch.testing.assert_close(metrics["indices"], expected_indices)
        torch.testing.assert_close(metrics["avg_prob"], expected_avg_prob)
        assert metrics["group_indices"].shape == (1, 2, 2, 2)
        assert torch.isfinite(metrics["H"])
        assert torch.isfinite(loss)

        values.grad = None
        loss.backward()
        assert values.grad is not None
        assert torch.isfinite(values.grad).all()


def test_direct_bchw_without_metrics_restores_layout_and_gradient() -> None:
    values = torch.randn(2, 4, 2, 3, generator=torch.Generator().manual_seed(7))
    values.requires_grad_()

    quantized, loss, metrics = _direct_quantizer()(values, collect_metrics=False)

    assert quantized.shape == values.shape
    torch.testing.assert_close(quantized, _expected_codes(values))
    assert loss.shape == torch.Size([])
    assert loss.item() == 0.0
    assert metrics == {}

    quantized.sum().backward()
    torch.testing.assert_close(values.grad, torch.full_like(values, 0.5))


def test_direct_bchw_rejects_wrong_channel_count() -> None:
    values = torch.randn(2, 3, 2, 4)

    try:
        _direct_quantizer()(values, collect_metrics=False)
    except AssertionError as error:
        assert str(error) == "Expected 4 dimensions, got 3"
    else:
        raise AssertionError("BCHW input with the wrong channel count was accepted")


def test_explicit_sequence_last_behavior_is_unchanged() -> None:
    values = torch.randn(2, 5, 4, generator=torch.Generator().manual_seed(11))

    quantized, loss, metrics = _direct_quantizer(input_format="blc")(
        values,
        collect_metrics=False,
    )

    assert quantized.shape == values.shape
    torch.testing.assert_close(quantized, _expected_codes(values))
    assert loss.item() == 0.0
    assert metrics == {}


def test_kronos_wrapper_declares_and_preserves_sequence_last_contract() -> None:
    wrapper = _wrapper()
    values = torch.randn(2, 5, 4, generator=torch.Generator().manual_seed(13))
    state_before = {key: value.clone() for key, value in wrapper.state_dict().items()}

    loss, quantized, indices = wrapper(values, collect_metrics=False)
    half_loss, half_quantized, half_indices = wrapper(
        values,
        half=True,
        collect_metrics=False,
    )

    assert wrapper.bsq.input_format == "blc"
    assert quantized.shape == values.shape
    assert indices.shape == (2, 5)
    assert isinstance(half_indices, list)
    assert [item.shape for item in half_indices] == [(2, 5), (2, 5)]
    torch.testing.assert_close(half_quantized, quantized)
    assert loss.item() == half_loss.item() == 0.0

    codebook_values = wrapper.bsq.get_codebook_entry(indices)
    group_indices = wrapper.bsq.codes_to_group_indexes(quantized)
    group_codebook_values = wrapper.bsq.get_group_codebook_entry(group_indices)
    assert codebook_values.shape == quantized.shape
    assert group_codebook_values.shape == quantized.shape

    state_after = wrapper.state_dict()
    assert state_after.keys() == state_before.keys()
    for key in state_before:
        torch.testing.assert_close(state_after[key], state_before[key])

    restored = _wrapper()
    restored.load_state_dict(state_before, strict=True)
    assert restored.state_dict().keys() == state_before.keys()


@pytest.mark.parametrize("input_format", ["blc", "bchw"])
@pytest.mark.parametrize("l2_norm", [False, True])
@pytest.mark.parametrize("soft_entropy", [False, True])
@pytest.mark.parametrize("collect_metrics", [False, True])
def test_exhaustive_codewords_and_entropy_gradients(
    input_format, l2_norm, soft_entropy, collect_metrics
):
    quantizer = _direct_quantizer(
        input_format=input_format, l2_norm=l2_norm, soft_entropy=soft_entropy
    ).eval()
    # Independent binary expansion, not the quantizer's inverse implementation.
    ids = torch.arange(16)
    signs = (((ids[:, None] >> torch.tensor([3, 2, 1, 0])) & 1) * 2 - 1).float()
    values = signs.reshape(2, 8, 4)
    expected_indices = ids.reshape(2, 8)
    if input_format == "bchw":
        values = values.reshape(2, 2, 4, 4).permute(0, 3, 1, 2)
        expected_indices = expected_indices.reshape(2, 2, 4)
    values = values.clone().requires_grad_()
    quantized, loss, metrics = quantizer(values, collect_metrics=collect_metrics)
    scale = 0.5 if l2_norm else 1.0
    torch.testing.assert_close(quantized, values * scale)
    if collect_metrics:
        torch.testing.assert_close(metrics["indices"], expected_indices)
        torch.testing.assert_close(metrics["used_codes"], ids)
        torch.testing.assert_close(quantizer.get_codebook_entry(metrics["indices"]), quantized)
        torch.testing.assert_close(quantizer.get_group_codebook_entry(metrics["group_indices"]), quantized)
        torch.testing.assert_close(metrics["avg_prob"], torch.full((4, 2), 0.5))
        torch.testing.assert_close(metrics["H"], 4.0 * torch.log(torch.tensor(2.0)))
        assert torch.isfinite(loss)
        loss.backward()
    else:
        assert metrics == {}
        assert loss.item() == 0.0
        quantized.sum().backward()
        torch.testing.assert_close(values.grad, torch.full_like(values, scale))
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_hard_blc_entropy_matches_histogram_and_declared_surrogate_gradient():
    quantizer = _direct_quantizer(input_format="blc", soft_entropy=False).eval()
    quantizer.beta = 0.0
    quantizer.gamma0 = 0.0
    ids = torch.tensor([[0, 0, 1, 3, 7, 15]])
    values = (((ids[..., None] >> torch.tensor([3, 2, 1, 0])) & 1) * 2 - 1).float()
    values.requires_grad_()
    _, loss, metrics = quantizer(values)
    counts = torch.bincount(ids.flatten(), minlength=16).float()
    probs = (counts + 1e-4) / (counts.sum() + 16 * 1e-4)
    expected_entropy = -(probs * probs.log()).sum()
    torch.testing.assert_close(metrics["H"], expected_entropy)
    positive = (values.detach() > 0).float().mean(dim=(0, 1))
    torch.testing.assert_close(metrics["avg_prob"], torch.stack([1 - positive, positive], dim=-1))
    loss.backward()
    # codebook_entropy uses a documented straight-through surrogate, not the
    # derivative of the discrete histogram (which is zero almost everywhere).
    expected_grad = ((probs[ids].log() + 1) / ids.numel() / 4).unsqueeze(-1) * values.detach()
    torch.testing.assert_close(values.grad, expected_grad)
