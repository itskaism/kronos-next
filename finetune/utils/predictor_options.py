"""Explicit predictor objectives, shared by the CSV and Qlib trainers."""

S1_CONDITIONING = ("sampled", "teacher_forced")


def resolve_s1_conditioning(config):
    """Keep the historical sampled objective unless explicitly changed."""
    values = config if isinstance(config, dict) else vars(config)
    policy = values.get("s1_conditioning", "sampled")
    if policy not in S1_CONDITIONING:
        raise ValueError("s1_conditioning must be sampled or teacher_forced")
    return policy


def bind_predictor_options(model, config):
    """Record resolved objectives in recovery identity and inference exports."""
    policy = resolve_s1_conditioning(config)
    values = config if isinstance(config, dict) else vars(config)
    values["s1_conditioning"] = policy
    module = model.module if hasattr(model, "module") else model
    module._predictor_training_options = {
        "schema": 1,
        "s1_conditioning": policy,
        "validation_s1_conditioning": "teacher_forced",
        "validation_metric": "owned_target_token_cross_entropy",
    }
    return policy


def predictor_forward(model, first, second, stamps, s1_targets, *, policy):
    """S2 conditions on the same step's true or sampled S1, never another row."""
    if policy == "sampled":
        return model(first, second, stamps)
    if policy != "teacher_forced":
        raise ValueError("s1_conditioning must be sampled or teacher_forced")
    return model(first, second, stamps, use_teacher_forcing=True, s1_targets=s1_targets)
