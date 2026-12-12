"""Operator-selected native inference for released, manifest-verified web models."""

import json
from pathlib import Path
from secrets import randbits

from huggingface_hub import snapshot_download

from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS, RELEASED_PAIR_MANIFESTS
from kronos_ops.native_engine import NativeForecastEngine
from model.forecast import COLUMNS

_GENERATORS = ("native_splitmix64_inverse_cdf", "torch_multinomial")


class NativeWebPredictor:
    def __init__(self, engine, device, max_context, identities):
        self.model = engine
        self.device = device
        self.max_context = max_context
        self._pinned_checkpoints = identities

    def forecast(
        self,
        *,
        df,
        x_timestamp,
        y_timestamp,
        pred_len,
        T,
        top_p,
        sample_count,
        provenance,
        timeframe=None,
        top_k=0,
        seed=None,
        use_cache=False,
        generator=None,
    ):
        if len(df) != len(x_timestamp) or len(y_timestamp) != pred_len:
            raise ValueError("Native input and timestamps must have matching lengths")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if not isinstance(use_cache, bool):
            raise ValueError("use_cache must be a boolean")
        if seed is None:
            request_seed = randbits(63)
        elif isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63)")
        else:
            request_seed = seed
        if generator is not None and (not isinstance(generator, str) or generator not in _GENERATORS):
            raise ValueError(f"generator must be one of {_GENERATORS}")
        columns = list(COLUMNS[:4])
        if "volume" in df:
            columns.append("volume")
        elif "amount" in df:
            df = df.assign(volume=0.0)
            columns.append("volume")
        if "amount" in df:
            columns.append("amount")
        sampling = {"temperature": T, "top_k": top_k, "top_p": top_p}
        if generator is not None:
            sampling["generator"] = generator
        spec = {
            "id": "web",
            "values": df[columns].to_numpy().tolist(),
            "timestamps": [v.isoformat() for v in x_timestamp],
            "future_timestamps": [v.isoformat() for v in y_timestamp],
            "sample_count": sample_count,
            "seed": request_seed,
            "sampling": sampling,
        }
        if timeframe is not None:
            spec["timeframe"] = timeframe
        return self.model.forecast_results(
            {"schema_version": 1, "request_id": "web", "series": [spec], "use_cache": use_cache},
            provenance=provenance,
        )["web"]


def load_registered_native(config, device):
    if device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("native web inference supports CPU or CUDA device zero")
    name = config["name"]
    manifest = json.loads(
        (
            Path(__file__).resolve().parents[1] / RELEASED_PAIR_MANIFESTS[name]
        ).read_text()
    )
    artifacts = {a["role"]: a for a in manifest["artifacts"]}
    files = ("config.json", "model.safetensors")
    expected = {}
    paths = {}
    identities = {}
    for role, key in [("model", "model_id"), ("tokenizer", "tokenizer_id")]:
        a = artifacts["checkpoint" if role == "model" else role]
        repo = config[key]
        revision = PINNED_HUB_REVISIONS[repo]
        if (a["repo_id"], a["revision"]) != (repo, revision):
            raise ValueError("registered pair does not match its release manifest")
        hashes = {f["path"]: f["sha256"] for f in a["files"]}
        expected[role] = {file: hashes[file] for file in files}
        identities[role] = {"repo_id": repo, "revision": revision}
    for role, pin in identities.items():
        paths[role] = snapshot_download(**pin, allow_patterns=list(files))
    return _load_verified(paths, expected, identities, config, device)


def load_trained_native(local, config, device):
    identity = local["checkpoint_identity"]
    keys = {"model": "predictor", "tokenizer": "tokenizer"}
    paths = {role: local[key] for role, key in keys.items()}
    expected = {role: {name: identity[key]["files"][name] for name in ("config.json", "model.safetensors")}
                for role, key in keys.items()}
    return _load_verified(paths, expected, identity, config, device)


def _load_verified(paths, expected, identities, config, device):
    engine = NativeForecastEngine(
        paths["model"],
        paths["tokenizer"],
        device="cuda" if device == "cuda:0" else device,
        max_context=config["context_length"],
        evidence=True,
    )
    if engine.loaded_files != expected:
        raise ValueError("decoded checkpoint bytes differ from the registered identity")
    return NativeWebPredictor(engine, device, config["context_length"], identities)
