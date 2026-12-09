"""Explicit predictor objectives, shared by the CSV and Qlib trainers."""

import torch

S1_CONDITIONING = ("sampled", "teacher_forced")
PREDICTOR_PRECISIONS = ("fp32", "bf16")


def resolve_s1_conditioning(config):
    """Keep the historical sampled objective unless explicitly changed."""
    values = config if isinstance(config, dict) else vars(config)
    policy = values.get("s1_conditioning", "sampled")
    if policy not in S1_CONDITIONING:
        raise ValueError("s1_conditioning must be sampled or teacher_forced")
    return policy


def resolve_predictor_precision(config):
    values = config if isinstance(config, dict) else vars(config)
    precision = values.get("predictor_precision", "fp32")
    if precision not in PREDICTOR_PRECISIONS:
        raise ValueError("predictor_precision must be fp32 or bf16")
    return precision


def validate_predictor_precision(precision, device):
    """Refuse emulation/CPU fallback for the opt-in CUDA BF16 mode."""
    if precision not in PREDICTOR_PRECISIONS:
        raise ValueError("predictor_precision must be fp32 or bf16")
    device = torch.device(device)
    if precision == "bf16":
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("predictor_precision=bf16 requires a CUDA device with native BF16 support")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("predictor_precision=bf16 requires native BF16 support on the selected CUDA device")


def predictor_autocast(device, precision):
    """Autocast only predictor forward/loss; parameters and optimizer stay FP32."""
    if precision not in PREDICTOR_PRECISIONS:
        raise ValueError("predictor_precision must be fp32 or bf16")
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                          enabled=precision == "bf16")


def encode_frozen(tokenizer, values):
    """Keep binary tokenizer decisions outside ambient mixed precision."""
    with torch.no_grad(), torch.autocast(device_type=values.device.type, enabled=False):
        return tokenizer.encode(values.float(), half=True)


def bind_predictor_options(model, config):
    """Resolve the objective into the config (and so the resume identity) and the export."""
    policy = resolve_s1_conditioning(config)
    precision = resolve_predictor_precision(config)
    values = config if isinstance(config, dict) else vars(config)
    values["s1_conditioning"] = policy
    values["predictor_precision"] = precision
    module = model.module if hasattr(model, "module") else model
    validate_predictor_precision(precision, next(module.parameters()).device)
    if any(parameter.is_floating_point() and parameter.dtype != torch.float32 for parameter in module.parameters()):
        raise ValueError("Predictor training requires FP32 parameters; predictor_precision controls autocast only")
    module._predictor_training_options = {"schema": 1, "s1_conditioning": policy, "predictor_precision": precision}
    return policy



def bind_frozen_tokenizer(model, tokenizer):
    """Bind export token semantics once; exact-resume already identifies the tokenizer."""
    from kronos_ops.checkpoint_pairing import require_pair
    from kronos_ops.state_identity import constructor_config_digest, state_digest
    module = model.module if hasattr(model, "module") else model
    require_pair(module, tokenizer)
    if tokenizer.training or any(parameter.requires_grad for parameter in tokenizer.parameters()):
        raise ValueError("Predictor training must bind a frozen eval-mode tokenizer")
    module._training_tokenizer_pair = {
        "tokenizer_state_sha256": state_digest(tokenizer),
        "tokenizer_config_sha256": constructor_config_digest(tokenizer),
    }

def predictor_forward(model, first, second, stamps, s1_targets, *, policy):
    """S2 conditions on the same step's true or sampled S1, never another row."""
    if policy == "sampled":
        return model(first, second, stamps)
    if policy != "teacher_forced":
        raise ValueError("s1_conditioning must be sampled or teacher_forced")
    return model(first, second, stamps, use_teacher_forcing=True, s1_targets=s1_targets)
