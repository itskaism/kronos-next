"""Synthetic tiny conditioned checkpoints for native numerical parity, never quality evidence."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from model import Kronos, KronosPredictor, KronosTokenizer
from model.timeframes import TIMEFRAME_IDS


def _save(path: Path, tensors: dict) -> None:
    save_file({key: value.detach().cpu().contiguous() for key, value in tensors.items()}, str(path))


def write_conditioned_fixture(root: Path, devices: list[str], recorder_type) -> dict:
    """Write deterministic random weights and outputs independently of released checkpoint pins."""
    folder = root / "synthetic-conditioned"
    folder.mkdir(exist_ok=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1357)
        model = Kronos(
            s1_bits=2, s2_bits=2, n_layers=1, d_model=16, n_heads=4, ff_dim=32,
            ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0,
            token_dropout_p=0.0, learn_te=True,
        ).eval()
        tokenizer = KronosTokenizer(
            d_in=6, d_model=16, n_heads=4, ff_dim=32, n_enc_layers=2, n_dec_layers=2,
            ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0,
            s1_bits=2, s2_bits=2, beta=0.25, gamma0=1.0, gamma=1.0, zeta=1.0, group_size=2,
        ).eval()
        # Deliberately reverse registry order: H1 must still use row 4, M5 row 1.
        model.configure_timeframes(["H1", "M5"])
    with torch.no_grad():
        ramp = torch.arange(model.d_model, dtype=torch.float32) / model.d_model
        model.timeframe_embedding.weight[TIMEFRAME_IDS["H1"]].copy_(ramp + 0.25)
        model.timeframe_embedding.weight[TIMEFRAME_IDS["M5"]].copy_(-ramp - 0.5)
    model.save_pretrained(folder / "model")
    tokenizer.save_pretrained(folder / "tokenizer")
    first = torch.arange(14, dtype=torch.int64).reshape(2, 7) % 4
    second = (first + 2) % 4
    query = torch.tensor([[1], [3]], dtype=torch.int64)
    calendar = torch.tensor([[5 * i, 9, 2, 3, 1] for i in range(7)], dtype=torch.int64)
    row = np.arange(14, dtype=np.float64)
    price = 100.0 + np.sin(row)
    values = np.stack((price, price + 1.0, price - 1.0, price + 0.1, row + 10.0, row * 10.0 + 1200.0), axis=1)
    wall = np.arange(14, dtype=np.int64) * 60 + 1_700_000_000
    frame = pd.DataFrame(values, columns=["open", "high", "low", "close", "volume", "amount"])
    times = pd.Series(pd.to_datetime(wall, unit="s"))
    device_meta = {}
    for device in devices:
        destination = folder / device
        destination.mkdir(exist_ok=True)
        predictor = KronosPredictor(model, tokenizer, device=device, max_context=8)
        first_device, second_device, query_device = (t.to(device) for t in (first, second, query))
        logits_by_name = {}
        for name in model.timeframes:
            identity = torch.full((2, 7, 1), TIMEFRAME_IDS[name], dtype=torch.int64)
            stamp = torch.cat((calendar.unsqueeze(0).expand(2, -1, -1), identity), dim=-1).to(device)
            with torch.no_grad():
                logits, context = model.decode_s1(first_device, second_device, stamp)
                _save(destination / f"components_{name}.safetensors", {
                    "s1_ids": first, "s2_ids": second, "x_stamp": stamp,
                    "s1_logits": logits, "context": context, "s2_query": query,
                    "s2_logits_query": model.decode_s2(context, query_device),
                    "s2_logits_full": model.decode_s2(context, first_device),
                })
            logits_by_name[name] = logits.detach().cpu()
            for case, top_k, top_p in [("greedy", 1, 1.0), ("sampled", 0, 0.9)]:
                uniforms = None if case == "greedy" else (
                    1.0 - np.random.default_rng(2468).random(9 * 2 * 2, dtype=np.float32))
                for use_cache in (False, True):
                    with recorder_type(uniforms) as recorder:
                        result = predictor.forecast(
                            frame.iloc[:5], times.iloc[:5], times.iloc[5:], pred_len=9,
                            sample_count=2, top_k=top_k, top_p=top_p, seed=7, verbose=False,
                            timeframe=name, use_cache=use_cache,
                        )
                    draws = torch.stack(recorder.draws).view(9, 2, 2)
                    tensors = {
                        "values": torch.from_numpy(values), "wall_seconds": torch.from_numpy(wall),
                        "raw": torch.from_numpy(np.ascontiguousarray(result.raw_paths[0], dtype=np.float32)),
                        "repaired": torch.from_numpy(np.ascontiguousarray(result.repaired_paths[0], dtype=np.float32)),
                        "s1_tokens": draws[:, 0].contiguous(), "s2_tokens": draws[:, 1].contiguous(),
                    }
                    if uniforms is not None:
                        assert recorder.position == len(uniforms)
                        tensors["uniforms"] = torch.from_numpy(uniforms)
                        assert torch.unique(draws).numel() > 1, "Sampled case must exercise multiple token IDs"
                    suffix = "_cache" if use_cache else ""
                    _save(destination / f"forecast_{name}_{case}{suffix}.safetensors", tensors)
        difference = (logits_by_name["H1"] - logits_by_name["M5"]).abs().max().item()
        assert difference > 1e-4, "Conditioning negative control must actually change logits"
        device_meta[device] = {"different_identity_max_logit_difference": difference}
    return {
        "dir": folder.name, "kind": "synthetic_random_tiny_conditioned", "seed": 1357,
        "devices": device_meta, "torch": torch.__version__, "timeframes": list(model.timeframes),
        "canonical_ids": {name: TIMEFRAME_IDS[name] for name in model.timeframes},
        "forecast": {"history": 5, "pred_len": 9, "samples": 2, "max_context": 8,
                     "cases": ["greedy", "sampled"], "cache": [False, True]},
        "evidence_limit": "Numerical parity only; synthetic weights are not released checkpoint or model quality evidence.",
    }
