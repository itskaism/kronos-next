"""Model-size label of the trainers (upstream pull request #430)."""
import pytest
import torch

from finetune.utils.training_utils import format_parameter_count, get_model_size


@pytest.mark.parametrize("count,label", [
    (0, "0"), (49, "49"), (999, "999"), (1_000, "1.0K"), (50_500, "50.5K"), (999_949, "999.9K"),
    (999_950, "1.0M"), (1_500_000, "1.5M"), (7_100_000, "7.1M"), (999_949_999, "999.9M"),
    (999_950_000, "1.0B"), (175_000_000_000, "175.0B"),
])
def test_parameter_count_label(count, label):
    assert format_parameter_count(count) == label


def test_label_never_shows_a_thousand_of_a_unit():
    for exponent in range(0, 12):
        for mantissa in (0.9994, 0.9995, 0.99949, 0.99995, 0.999951, 1.0):
            label = format_parameter_count(int(mantissa * 10 ** exponent))
            assert not label.startswith("1000.0"), label


def test_model_size_counts_trainable_parameters_only():
    model = torch.nn.Module()
    model.trainable = torch.nn.Parameter(torch.zeros(999_950))
    model.frozen = torch.nn.Parameter(torch.zeros(123_456), requires_grad=False)
    assert get_model_size(model) == "1.0M"  # was "1000.0K"


def test_csv_tokenizer_trainer_uses_the_shared_function():
    from finetune_csv import finetune_tokenizer

    assert finetune_tokenizer.get_model_size is get_model_size
