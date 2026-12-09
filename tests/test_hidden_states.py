"""Per-layer native states preserve the ordinary decode path (issue #2)."""
import copy

import pytest
import torch

from model.onnx_backend import OnnxKronos
from tests.test_core_numerics import tiny_pair


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("conditioned", [False, True])
def test_hidden_states_are_block_outputs_without_changing_logits(training, conditioned):
    torch.manual_seed(928)
    model, _ = tiny_pair(dropout=.2)
    model.transformer.extend([copy.deepcopy(model.transformer[0]) for _ in range(2)])
    model.n_layers = 3
    if conditioned:
        model.configure_timeframes(["M5"])
    model.train(training)
    pre, post = torch.randint(0, 4, (2, 2, 5))
    stamp = torch.zeros(2, 5, 6 if conditioned else 5)
    stamp[..., 3:5] = 1
    if conditioned:
        from model.timeframes import TIMEFRAME_IDS
        stamp[..., 5] = TIMEFRAME_IDS["M5"]
    padding = torch.tensor([[False, False, True, False, False], [False] * 5])
    torch.manual_seed(49)
    default = model.decode_s1(pre, post, stamp, padding)
    torch.manual_seed(49)
    disabled = model.decode_s1(pre, post, stamp, padding, output_hidden_states=False)
    observed = []
    hooks = [layer.register_forward_hook(lambda _module, _args, output: observed.append(output))
             for layer in model.transformer]
    try:
        torch.manual_seed(49)
        logits, context, states = model.decode_s1(pre, post, stamp, padding, output_hidden_states=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(default) == len(disabled) == 2
    for original, explicit, enabled in zip(default, disabled, (logits, context)):
        assert torch.equal(original, explicit)
        assert torch.equal(original, enabled)
    assert len(states) == 3
    for actual, block_output in zip(states, observed):
        assert actual is block_output
        assert actual.shape == (2, 5, model.d_model)
    assert torch.equal(context, model.norm(states[-1]))
    states[0].sum().backward()
    assert model.embedding.emb_s1.weight.grad is not None


def test_onnx_refuses_hidden_states_before_accessing_a_graph():
    model = object.__new__(OnnxKronos)
    with pytest.raises(NotImplementedError, match="ONNX.*per-layer hidden states.*PyTorch"):
        model.decode_s1(None, None, output_hidden_states=True)


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_hidden_states_option_is_boolean(value):
    model, _ = tiny_pair()
    with pytest.raises(ValueError, match="output_hidden_states must be boolean"):
        model.decode_s1(None, None, output_hidden_states=value)
