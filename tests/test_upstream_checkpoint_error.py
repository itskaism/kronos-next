"""A checkpoint without a usable config.json is reported as that.

Upstream issue #11 and its many duplicates report "__init__() missing 16 required positional
arguments" when the checkpoint was not downloaded or the path was wrong.  Tiny randomly initialised
models, local directories only.
"""
import pytest
import torch

from model import Kronos, KronosTokenizer

TOKENIZER = dict(d_in=6, d_model=32, n_heads=2, ff_dim=64, n_enc_layers=2, n_dec_layers=2, ffn_dropout_p=0.0,
                 attn_dropout_p=0.0, resid_dropout_p=0.0, s1_bits=4, s2_bits=4, beta=1.0, gamma0=1.0, gamma=1.0,
                 zeta=1.0, group_size=4)
PREDICTOR = dict(s1_bits=4, s2_bits=4, n_layers=2, d_model=32, n_heads=2, ff_dim=64, ffn_dropout_p=0.0,
                 attn_dropout_p=0.0, resid_dropout_p=0.0, token_dropout_p=0.0, learn_te=True)


@pytest.mark.parametrize("cls", [KronosTokenizer, Kronos])
def test_a_directory_without_config_is_reported_as_a_missing_checkpoint(tmp_path, cls):
    with pytest.raises(FileNotFoundError, match="config.json") as error:
        cls.from_pretrained(str(tmp_path), local_files_only=True)
    assert str(tmp_path) in str(error.value) and "required positional" not in str(error.value)


def test_a_tokenizer_checkpoint_given_to_the_predictor_names_what_is_missing(tmp_path):
    KronosTokenizer(**TOKENIZER).save_pretrained(tmp_path)
    with pytest.raises(FileNotFoundError, match="another class") as error:
        Kronos.from_pretrained(str(tmp_path), local_files_only=True)
    assert "n_layers" in str(error.value) and "learn_te" in str(error.value)


@pytest.mark.parametrize("cls,settings", [(KronosTokenizer, TOKENIZER), (Kronos, PREDICTOR)])
def test_a_saved_checkpoint_still_loads(tmp_path, cls, settings):
    torch.manual_seed(0)
    model = cls(**settings)
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(str(tmp_path), local_files_only=True)
    saved, restored = model.state_dict(), loaded.state_dict()
    assert saved.keys() == restored.keys()
    assert all(torch.equal(saved[name], restored[name]) for name in saved)
