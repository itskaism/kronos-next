"""Canonical named-tensor state identity shared by training and inference."""
import hashlib
import json

import torch


def state_digest(model):
    """``named_tensors_sha256_v1``; preserve the exact-resume byte recipe."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def constructor_config_digest(model):
    """Hash the native class's explicit, JSON-compatible checkpoint configuration."""
    config = model.checkpoint_config()
    payload = {"class": type(model).__name__, "config": config}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()
