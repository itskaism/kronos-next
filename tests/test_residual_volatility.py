import pytest
import torch

from kronos_ops.residual_volatility import ResidualVolatilityModel, qlike_loss


def model():
    return ResidualVolatilityModel(2, 8, 3, patch=2, width=8, heads=2, layers=1)


def inputs():
    x = torch.arange(32, dtype=torch.float32).reshape(2, 8, 2) / 32
    return x, torch.ones_like(x, dtype=torch.bool), torch.full((2, 3), 0.02)


def test_initial_forecast_is_exact_baseline_and_has_gradient():
    m = model()
    x, mask, baseline = inputs()
    forecast = m(x, mask, baseline)
    assert torch.equal(forecast, baseline)
    qlike_loss(baseline * 1.2, forecast).backward()
    assert torch.isfinite(m.head.weight.grad).all()
    assert torch.count_nonzero(m.head.weight.grad) > 0


def test_missing_payload_does_not_change_nonzero_head_forecast():
    m = model().eval()
    with torch.no_grad():
        m.head.weight.fill_(0.2)
        m.head.bias.fill_(0.1)
        x, mask, baseline = inputs()
        mask[:, 1:4, 0] = False
        changed = x.clone()
        changed[~mask] = float("nan")
        assert torch.equal(m(x, mask, baseline), m(changed, mask, baseline))
        assert not torch.equal(m(x, mask, baseline), baseline)


@pytest.mark.parametrize("kind", ["mask", "empty", "observed_nan", "baseline_zero",
                                 "baseline_inf", "shape", "all_missing"])
def test_invalid_inputs_fail(kind):
    x, mask, baseline = inputs()
    if kind == "mask":
        mask = mask.float()
    elif kind == "empty":
        x, mask, baseline = x[:0], mask[:0], baseline[:0]
    elif kind == "observed_nan":
        x[0, 0, 0] = float("nan")
    elif kind == "baseline_zero":
        baseline[0, 0] = 0
    elif kind == "baseline_inf":
        baseline[0, 0] = float("inf")
    elif kind == "shape":
        baseline = baseline[:, :2]
    else:
        mask[0] = False
    with pytest.raises(ValueError):
        model()(x, mask, baseline)


def test_bounded_positive_correction_and_qlike():
    m = model()
    x, mask, baseline = inputs()
    with torch.no_grad():
        m.head.bias.copy_(torch.tensor([100., -100., 0.]))
        f = m(x, mask, baseline)
    assert torch.allclose(f / baseline, torch.exp(torch.tensor([2., -2., 0.])))
    assert qlike_loss(baseline, baseline).item() == 0
    assert qlike_loss(baseline, f).item() > 0
    with pytest.raises(ValueError):
        qlike_loss(baseline * 0, f)


def test_bfloat16_autocast_keeps_variances_float32():
    x, mask, baseline = inputs()
    m = model().train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        f = m(x, mask, baseline)
        loss = qlike_loss(baseline * 2, f)
    assert f.dtype == torch.float32
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(m.head.weight.grad).all()


def test_tiny_planted_signal_can_be_learned():
    # A synthetic mechanism check, not a market benchmark. Distinct future
    # samples are generated independently of the training samples.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        x = torch.randn(96, 8, 2)
        mask = torch.ones_like(x, dtype=torch.bool)
        baseline = torch.full((96, 3), 0.02)
        actual = baseline * torch.exp(0.8 * x[:, :, :1].mean(dim=1))
        m = model()
        opt = torch.optim.AdamW(m.parameters(), lr=0.01)
        for _ in range(50):
            opt.zero_grad()
            qlike_loss(actual[:64], m(x[:64], mask[:64], baseline[:64])).backward()
            opt.step()
        with torch.no_grad():
            result = m(x[64:], mask[64:], baseline[64:])
            assert qlike_loss(actual[64:], result) < qlike_loss(actual[64:], baseline[64:]) * 0.5
