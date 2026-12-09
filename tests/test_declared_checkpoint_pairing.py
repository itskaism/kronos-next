"""Local training declarations bind a predictor to exact tokenizer contents."""
import hashlib
import json

import pytest
import torch

from finetune.utils.exact_resume import state_digest as resume_digest
from kronos_ops.checkpoint_pairing import load_pairing_declaration, require_pair
from kronos_ops.state_identity import state_digest, constructor_config_digest
from model import Kronos, KronosPredictor, KronosTokenizer
from model.onnx_backend import export_onnx_bundle, load_local_checkpoint
from tests.test_core_numerics import tiny_pair
from tests.test_core_paths_cache import frame_inputs


def declared_pair(tmp_path, *, version=2):
    model, tokenizer = tiny_pair()
    model_path, tokenizer_path = tmp_path / "model", tmp_path / "tokenizer"
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(tokenizer_path)
    record = {"schema_version": version, "digest_algorithm": "named_tensors_sha256_v1",
              "model_state_sha256": state_digest(model), "tokenizer_state_sha256": state_digest(tokenizer)}
    if version == 2:
        record.update({"config_digest_algorithm": "constructor_config_sha256_v1",
                       "model_config_sha256": constructor_config_digest(model),
                       "tokenizer_config_sha256": constructor_config_digest(tokenizer)})
    (model_path / "training_options.json").write_text(json.dumps({"checkpoint_pairing": record}))
    return model, tokenizer, model_path, tokenizer_path, record


def test_shared_state_digest_preserves_exact_resume_byte_recipe():
    model, _ = tiny_pair()
    expected = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        expected.update(name.encode())
        expected.update(str((str(value.dtype), tuple(value.shape))).encode())
        expected.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    assert state_digest(model) == resume_digest(model) == expected.hexdigest()


@pytest.mark.parametrize("loader", ["hub_local", "strict_local"])
@pytest.mark.parametrize("version", [1, 2])
def test_local_load_and_public_constructor_accept_only_the_declared_tokenizer(tmp_path, loader, version):
    _, tokenizer, model_path, tokenizer_path, declaration = declared_pair(tmp_path, version=version)
    if loader == "hub_local":
        model = Kronos.from_pretrained(str(model_path), strict=True)
        tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path), strict=True)
    else:
        model, _ = load_local_checkpoint(model_path, kind="model")
        tokenizer, _ = load_local_checkpoint(tokenizer_path, kind="tokenizer")
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frame, xt, yt = frame_inputs()
    result = predictor.forecast(frame, xt, yt, 2, seed=3, verbose=False)
    assert require_pair(model, tokenizer) == declaration
    assert "checkpoint_pairing" not in result.metadata
    assert "constructor_config_sha256" not in result.metadata["checkpoints"]["model"]
    _, other_tokenizer = tiny_pair()  # exactly the same bit widths, different contents
    with pytest.raises(ValueError, match="declared training tokenizer"):
        KronosPredictor(model, other_tokenizer, device="cpu")


def test_declaration_is_checked_against_loaded_model_contents(tmp_path):
    _, _, model_path, _, declaration = declared_pair(tmp_path)
    declaration["model_state_sha256"] = "0" * 64
    (model_path / "training_options.json").write_text(json.dumps({"checkpoint_pairing": declaration}))
    with pytest.raises(ValueError, match="Declared model state"):
        Kronos.from_pretrained(str(model_path), strict=True)
    with pytest.raises(ValueError, match="Declared model state"):
        load_local_checkpoint(model_path, kind="model")


def test_onnx_conversion_refuses_a_declared_same_width_mismatch(tmp_path):
    pytest.importorskip("onnx")
    _, _, model_path, tokenizer_path, _ = declared_pair(tmp_path)
    _, other_tokenizer = tiny_pair()
    other_tokenizer.save_pretrained(tokenizer_path)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="declared training tokenizer"):
        export_onnx_bundle(tokenizer_path, model_path, output)
    assert not output.exists()


def test_model_finetuning_retains_tokenizer_binding_but_records_current_model(tmp_path):
    _, tokenizer, model_path, _, record = declared_pair(tmp_path)
    model = Kronos.from_pretrained(str(model_path), strict=True)
    with torch.no_grad():
        model.head.proj_s1.weight.add_(1)
    assert state_digest(model) != record["model_state_sha256"]
    assert require_pair(model, tokenizer) == record
    # The sidecar identifies the originally loaded export. It does not claim the
    # subsequently trained model still has that state; normal receipts hash it anew.
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=4)
    frame, xt, yt = frame_inputs()
    result = predictor.forecast(frame, xt, yt, 2, seed=3, verbose=False)
    assert result.metadata["checkpoints"]["model"] == predictor._checkpoint_identity(model)


def test_legacy_exports_without_binding_remain_supported(tmp_path):
    model, tokenizer = tiny_pair()
    model.save_pretrained(tmp_path)
    (tmp_path / "training_options.json").write_text(json.dumps({"old_training_setting": True}))
    loaded = Kronos.from_pretrained(str(tmp_path), strict=True)
    assert require_pair(loaded, tokenizer) is None


@pytest.mark.parametrize("mutation", ["version", "algorithm", "digest", "extra"])
def test_malformed_declared_bindings_are_not_silently_ignored(tmp_path, mutation):
    _, _, model_path, _, record = declared_pair(tmp_path)
    if mutation == "version":
        record["schema_version"] = True
    elif mutation == "algorithm":
        record["digest_algorithm"] = "unknown"
    elif mutation == "digest":
        record["tokenizer_state_sha256"] = "not a digest"
    else:
        record["unexpected"] = True
    (model_path / "training_options.json").write_text(json.dumps({"checkpoint_pairing": record}))
    with pytest.raises(ValueError, match="Invalid checkpoint_pairing"):
        load_pairing_declaration(model_path)


def test_sidecar_reader_refuses_symlinks_and_duplicate_json_keys(tmp_path):
    target = tmp_path / "actual.json"
    target.write_text("{}")
    sidecar = tmp_path / "training_options.json"
    sidecar.symlink_to(target)
    with pytest.raises(ValueError, match="stable regular file"):
        load_pairing_declaration(tmp_path)
    sidecar.unlink()
    sidecar.write_text('{"checkpoint_pairing":null,"checkpoint_pairing":null}')
    with pytest.raises(ValueError, match="duplicate"):
        load_pairing_declaration(tmp_path)


def test_schema2_refuses_same_tokenizer_weights_with_changed_constructor_settings(tmp_path):
    model, _ = tiny_pair()
    config = dict(d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=1, n_dec_layers=1,
                  ffn_dropout_p=0., attn_dropout_p=0., resid_dropout_p=0., s1_bits=2, s2_bits=2,
                  beta=.25, gamma0=1., gamma=1., zeta=1., group_size=2)
    tokenizer = KronosTokenizer(**config)
    other = KronosTokenizer(**{**config, "n_heads": 2})
    other.load_state_dict(tokenizer.state_dict(), strict=True)
    assert state_digest(tokenizer) == state_digest(other)
    assert constructor_config_digest(tokenizer) != constructor_config_digest(other)
    model._checkpoint_pairing = {"schema_version": 2, "digest_algorithm": "named_tensors_sha256_v1",
                                 "model_state_sha256": state_digest(model),
                                 "tokenizer_state_sha256": state_digest(tokenizer),
                                 "config_digest_algorithm": "constructor_config_sha256_v1",
                                 "model_config_sha256": constructor_config_digest(model),
                                 "tokenizer_config_sha256": constructor_config_digest(tokenizer)}
    require_pair(model, tokenizer)
    with pytest.raises(ValueError, match="tokenizer constructor config"):
        require_pair(model, other)


def test_schema2_refuses_changed_model_timeframe_config_with_the_same_tensors(tmp_path):
    model, tokenizer = tiny_pair()
    model.configure_timeframes(["M1", "H1"])
    model.save_pretrained(tmp_path)
    declaration = {"schema_version": 2, "digest_algorithm": "named_tensors_sha256_v1",
                   "model_state_sha256": state_digest(model), "tokenizer_state_sha256": state_digest(tokenizer),
                   "config_digest_algorithm": "constructor_config_sha256_v1",
                   "model_config_sha256": constructor_config_digest(model),
                   "tokenizer_config_sha256": constructor_config_digest(tokenizer)}
    (tmp_path / "training_options.json").write_text(json.dumps({"checkpoint_pairing": declaration}))
    config_file = tmp_path / "config.json"
    config = json.loads(config_file.read_text())
    config["timeframes"] = ["M1"]
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Declared model constructor config"):
        Kronos.from_pretrained(str(tmp_path), strict=True)



def test_constructor_config_is_explicit_and_returns_an_independent_copy():
    model, _ = tiny_pair()
    model.configure_timeframes(["M1", "H1"])
    expected = constructor_config_digest(model)
    config = model.checkpoint_config()
    config["timeframes"].clear()
    model._hub_mixin_config = {"irrelevant_private_mixin_state": True}
    assert constructor_config_digest(model) == expected
    assert model.checkpoint_config()["timeframes"] == ["M1", "H1"]


@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("loader", ["hub_local", "strict_local"])
def test_training_export_is_consumed_by_both_loaders(tmp_path, adapter, loader):
    from finetune.utils.adapters import export_inference, inject_adapters, LowRankLinear
    from finetune.utils.predictor_options import bind_predictor_options, bind_frozen_tokenizer
    model, tokenizer = tiny_pair()
    model.configure_timeframes(["M1", "H1"])
    tokenizer.eval().requires_grad_(False)
    bind_predictor_options(model, {})
    before_options = dict(model._predictor_training_options)
    bind_frozen_tokenizer(model, tokenizer)
    assert model._predictor_training_options == before_options
    if adapter:
        inject_adapters(model, {"adapter_rank": 2})
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, LowRankLinear):
                    layer.b.fill_(0.02)
    model_path = tmp_path / "export"
    tokenizer_path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokenizer_path)
    export_inference(model, model_path)
    record = load_pairing_declaration(model_path)
    assert record["schema_version"] == 2
    if loader == "hub_local":
        loaded = Kronos.from_pretrained(model_path, strict=True)
        tok = KronosTokenizer.from_pretrained(tokenizer_path, strict=True)
    else:
        loaded, _ = load_local_checkpoint(model_path, kind="model")
        tok, _ = load_local_checkpoint(tokenizer_path, kind="tokenizer")
    assert loaded.timeframes == ("M1", "H1")
    assert record["model_state_sha256"] == state_digest(loaded)
    KronosPredictor(loaded, tok, device="cpu")
    with torch.no_grad():
        tok.embed.weight.add_(1)
    with pytest.raises(ValueError, match="declared training tokenizer"):
        KronosPredictor(loaded, tok, device="cpu")
