"""Inference speed work must not change any sampled path.

Digests of the sampled tokens and the raw paths for a fixed grid of requests on small random
models were recorded from the code before the inference loop was optimised. They are checked
only in the environment they were recorded in: the same PyTorch build and the same processor
model or GPU. Other processors round float kernels differently, which changes the paths and can
change a sampled token, so elsewhere the test is skipped and names the environment. CPU matrix
products can also round differently with another thread count, so the requests run on one
intra-op thread. Run ``python -m tests.test_forecast_bit_identity`` to print the digests for the
current environment.
"""
from contextlib import contextmanager
import hashlib
import itertools
import platform

import numpy as np
import pandas as pd
import pytest
import torch

from model.kronos import Kronos, KronosPredictor, KronosTokenizer
from tests.data.synthetic_financial import synthetic_bars

HISTORY, HORIZON, MAX_CONTEXT = 10, 6, 12
SAMPLING = {"plain": (1.0, 0, 1.0), "nucleus": (1.0, 0, 0.9), "topk-nucleus-t0.8": (0.8, 5, 0.9)}
GRID = list(itertools.product((False, True), (1, 10), (1, 3), (7, 2026), SAMPLING))


def cpu_model():
    """The processor's model name; its float kernels decide how results round."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown processor"


def fingerprint(device):
    if device == "cuda":
        return f"torch-{torch.__version__}|cuda-{torch.version.cuda}|{torch.cuda.get_device_name(0)}"
    capability = torch.backends.cpu.get_cpu_capability()
    return f"torch-{torch.__version__}|{platform.machine()}|{capability}|{cpu_model()}"


def case_id(use_cache, samples, batch, seed, sampling):
    return f"cache-{'on' if use_cache else 'off'}|n{samples}|b{batch}|seed{seed}|{sampling}"


def small_pair(device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        model = Kronos(s1_bits=4, s2_bits=4, n_layers=2, d_model=32, n_heads=4, ff_dim=64,
                       ffn_dropout_p=0.1, attn_dropout_p=0.1, resid_dropout_p=0.1,
                       token_dropout_p=0.1, learn_te=True)
        tokenizer = KronosTokenizer(d_in=6, d_model=32, n_heads=4, ff_dim=64, n_enc_layers=2,
                                    n_dec_layers=2, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                                    resid_dropout_p=0.0, s1_bits=4, s2_bits=4, beta=0.05, gamma0=1.0,
                                    gamma=1.1, zeta=0.05, group_size=4)
    return KronosPredictor(model, tokenizer, device=device, max_context=MAX_CONTEXT)


def request(batch):
    bars = synthetic_bars(HISTORY + HORIZON + 40)
    frames, x_stamps, y_stamps = [], [], []
    for index in range(batch):
        window = bars.iloc[13 * index:13 * index + HISTORY + HORIZON].reset_index(drop=True)
        frames.append(window.iloc[:HISTORY][["open", "high", "low", "close", "volume", "amount"]])
        x_stamps.append(pd.Series(window["timestamps"].iloc[:HISTORY]))
        y_stamps.append(pd.Series(window["timestamps"].iloc[HISTORY:]))
    return frames, x_stamps, y_stamps


@contextmanager
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def digests(predictor, use_cache, samples, batch, seed, sampling):
    tokens = []
    decode = predictor.tokenizer.decode

    def record(x, half=False):
        tokens.extend(part.detach().cpu().numpy().astype("<i8").tobytes() for part in x)
        return decode(x, half=half)

    predictor.tokenizer.decode = record
    try:
        T, top_k, top_p = SAMPLING[sampling]
        with one_thread():
            result = predictor.forecast_batch(*request(batch), HORIZON, T=T, top_k=top_k, top_p=top_p,
                                              sample_count=samples, verbose=False, seed=seed,
                                              use_cache=use_cache)
    finally:
        del predictor.tokenizer.decode
    paths = np.ascontiguousarray(result.raw_paths, dtype="<f4")
    assert paths.shape == (batch, samples, HORIZON, 6)
    return (hashlib.sha256(b"".join(tokens)).hexdigest()[:16],
            hashlib.sha256(paths.tobytes()).hexdigest()[:16])


# {fingerprint: {case: (token digest, raw path digest)}}
EXPECTED = {
    'torch-2.13.0+cu130|x86_64|AVX2|13th Gen Intel(R) Core(TM) i9-13900K': {
        'cache-off|n1|b1|seed7|plain': ('f9c355e09c2f5ee7', 'adce90599fa32cbb'),
        'cache-off|n1|b1|seed7|nucleus': ('f9c355e09c2f5ee7', 'adce90599fa32cbb'),
        'cache-off|n1|b1|seed7|topk-nucleus-t0.8': ('d99148d6045eb5f7', 'da5c677457e7e6e7'),
        'cache-off|n1|b1|seed2026|plain': ('e0279736378bf559', '0ec603308ad970b1'),
        'cache-off|n1|b1|seed2026|nucleus': ('e0279736378bf559', '0ec603308ad970b1'),
        'cache-off|n1|b1|seed2026|topk-nucleus-t0.8': ('59d901ef2663b73b', 'f090c482d09f0453'),
        'cache-off|n1|b3|seed7|plain': ('88c8fe0d4b836c18', '1dd00d74fa11f794'),
        'cache-off|n1|b3|seed7|nucleus': ('550f2d8414ef2489', 'e6850179f0ec1846'),
        'cache-off|n1|b3|seed7|topk-nucleus-t0.8': ('47986ea793123753', '43e85d2dc043bc71'),
        'cache-off|n1|b3|seed2026|plain': ('edbf68b09cda17ce', 'c9071f1f9e77a8d6'),
        'cache-off|n1|b3|seed2026|nucleus': ('1edd7f40d2d6ca93', '3e674cf5bbf0879b'),
        'cache-off|n1|b3|seed2026|topk-nucleus-t0.8': ('d837d14c2782ca45', '73831b362c65039b'),
        'cache-off|n10|b1|seed7|plain': ('8770ae8e265da0bf', 'a703ca8e3c185c22'),
        'cache-off|n10|b1|seed7|nucleus': ('84cbfb0017efdba6', '58249a3f3f7fd86a'),
        'cache-off|n10|b1|seed7|topk-nucleus-t0.8': ('a022b8d9a46c40f1', '40aad26428925244'),
        'cache-off|n10|b1|seed2026|plain': ('9add46154cb5053c', 'd327598b738ee934'),
        'cache-off|n10|b1|seed2026|nucleus': ('b2571e5b9f64ec93', '2a534d22e839f65c'),
        'cache-off|n10|b1|seed2026|topk-nucleus-t0.8': ('0eb19f57c5264ee3', 'fa2988656ae3c0ba'),
        'cache-off|n10|b3|seed7|plain': ('ff40a814c90c5fc3', 'c136b7c13f2a9121'),
        'cache-off|n10|b3|seed7|nucleus': ('fc953645b92c4852', 'd626bd6366645662'),
        'cache-off|n10|b3|seed7|topk-nucleus-t0.8': ('97e2f06b1e45a8cd', '870a74cf45ad21bb'),
        'cache-off|n10|b3|seed2026|plain': ('d3d736f54980fa24', '65218818d76b1aba'),
        'cache-off|n10|b3|seed2026|nucleus': ('48f7f8fbfa9d85d2', '0cd0f2fd4c995f40'),
        'cache-off|n10|b3|seed2026|topk-nucleus-t0.8': ('7c6e4a494d64090e', 'b23687bda7a2f502'),
        'cache-on|n1|b1|seed7|plain': ('f9c355e09c2f5ee7', 'adce90599fa32cbb'),
        'cache-on|n1|b1|seed7|nucleus': ('f9c355e09c2f5ee7', 'adce90599fa32cbb'),
        'cache-on|n1|b1|seed7|topk-nucleus-t0.8': ('d99148d6045eb5f7', 'da5c677457e7e6e7'),
        'cache-on|n1|b1|seed2026|plain': ('e0279736378bf559', '0ec603308ad970b1'),
        'cache-on|n1|b1|seed2026|nucleus': ('e0279736378bf559', '0ec603308ad970b1'),
        'cache-on|n1|b1|seed2026|topk-nucleus-t0.8': ('59d901ef2663b73b', 'f090c482d09f0453'),
        'cache-on|n1|b3|seed7|plain': ('88c8fe0d4b836c18', '1dd00d74fa11f794'),
        'cache-on|n1|b3|seed7|nucleus': ('550f2d8414ef2489', 'e6850179f0ec1846'),
        'cache-on|n1|b3|seed7|topk-nucleus-t0.8': ('47986ea793123753', '43e85d2dc043bc71'),
        'cache-on|n1|b3|seed2026|plain': ('edbf68b09cda17ce', 'c9071f1f9e77a8d6'),
        'cache-on|n1|b3|seed2026|nucleus': ('1edd7f40d2d6ca93', '3e674cf5bbf0879b'),
        'cache-on|n1|b3|seed2026|topk-nucleus-t0.8': ('d837d14c2782ca45', '73831b362c65039b'),
        'cache-on|n10|b1|seed7|plain': ('8770ae8e265da0bf', 'a703ca8e3c185c22'),
        'cache-on|n10|b1|seed7|nucleus': ('84cbfb0017efdba6', '58249a3f3f7fd86a'),
        'cache-on|n10|b1|seed7|topk-nucleus-t0.8': ('a022b8d9a46c40f1', '40aad26428925244'),
        'cache-on|n10|b1|seed2026|plain': ('9add46154cb5053c', 'd327598b738ee934'),
        'cache-on|n10|b1|seed2026|nucleus': ('b2571e5b9f64ec93', '2a534d22e839f65c'),
        'cache-on|n10|b1|seed2026|topk-nucleus-t0.8': ('0eb19f57c5264ee3', 'fa2988656ae3c0ba'),
        'cache-on|n10|b3|seed7|plain': ('ff40a814c90c5fc3', 'c136b7c13f2a9121'),
        'cache-on|n10|b3|seed7|nucleus': ('fc953645b92c4852', 'd626bd6366645662'),
        'cache-on|n10|b3|seed7|topk-nucleus-t0.8': ('97e2f06b1e45a8cd', '870a74cf45ad21bb'),
        'cache-on|n10|b3|seed2026|plain': ('d3d736f54980fa24', '65218818d76b1aba'),
        'cache-on|n10|b3|seed2026|nucleus': ('48f7f8fbfa9d85d2', '0cd0f2fd4c995f40'),
        'cache-on|n10|b3|seed2026|topk-nucleus-t0.8': ('7c6e4a494d64090e', 'b23687bda7a2f502'),
    },
    'torch-2.13.0+cu130|cuda-13.0|NVIDIA GeForce RTX 4090': {
        'cache-off|n1|b1|seed7|plain': ('2e18fbef7cb06058', '78e553afc9a9bef8'),
        'cache-off|n1|b1|seed7|nucleus': ('1432920b7d4eaed9', 'a06735ecb19a8c2c'),
        'cache-off|n1|b1|seed7|topk-nucleus-t0.8': ('3658805ab1bf3e9f', 'f8a4307b19cd536c'),
        'cache-off|n1|b1|seed2026|plain': ('eb7204d727cad64a', 'f02dcd09aa9cd921'),
        'cache-off|n1|b1|seed2026|nucleus': ('eb7204d727cad64a', 'f02dcd09aa9cd921'),
        'cache-off|n1|b1|seed2026|topk-nucleus-t0.8': ('8e617117c52b27d6', '586cff46f789ce27'),
        'cache-off|n1|b3|seed7|plain': ('5962ac4e2ebf9a43', '6bfc8f82b9f049e5'),
        'cache-off|n1|b3|seed7|nucleus': ('0fce88a0e8017e86', '0bceb5bc3e237b56'),
        'cache-off|n1|b3|seed7|topk-nucleus-t0.8': ('4dffd1d65b282c27', 'e651062564ba5e88'),
        'cache-off|n1|b3|seed2026|plain': ('0d27ac6cb11ab92a', 'c725895256ba8d35'),
        'cache-off|n1|b3|seed2026|nucleus': ('0d27ac6cb11ab92a', 'c725895256ba8d35'),
        'cache-off|n1|b3|seed2026|topk-nucleus-t0.8': ('dfae907f5b79d046', 'd99e584b0c01538f'),
        'cache-off|n10|b1|seed7|plain': ('c8b8536c65f17793', 'b0f09837d9ee9ccb'),
        'cache-off|n10|b1|seed7|nucleus': ('e27e5d08122d0f06', '4a02c3c6f94d1a3a'),
        'cache-off|n10|b1|seed7|topk-nucleus-t0.8': ('417c6d4f1a6802bc', '37662e2b7dc22ee4'),
        'cache-off|n10|b1|seed2026|plain': ('65c5f3c6e986f7d5', '051cba4f87644dca'),
        'cache-off|n10|b1|seed2026|nucleus': ('07eb8e38752399fb', '46c7223c313d2504'),
        'cache-off|n10|b1|seed2026|topk-nucleus-t0.8': ('23f0e30ea8b19b20', '2c934d345d6b816c'),
        'cache-off|n10|b3|seed7|plain': ('8ca22aae05e25a80', 'c54fdd2cd399ca12'),
        'cache-off|n10|b3|seed7|nucleus': ('a6d27ddfcb44e839', 'f72e5a4d1640ef62'),
        'cache-off|n10|b3|seed7|topk-nucleus-t0.8': ('8be6ea9aa3dcd14d', 'e7fd2f8a347b9a11'),
        'cache-off|n10|b3|seed2026|plain': ('f4fad6f4571ba710', '3b0c007ab583b11e'),
        'cache-off|n10|b3|seed2026|nucleus': ('4f9c32a46503e571', '2210b79ac3b0ac02'),
        'cache-off|n10|b3|seed2026|topk-nucleus-t0.8': ('9d572437158b096c', 'a0dfab01885f39ab'),
        'cache-on|n1|b1|seed7|plain': ('2e18fbef7cb06058', '78e553afc9a9bef8'),
        'cache-on|n1|b1|seed7|nucleus': ('1432920b7d4eaed9', 'a06735ecb19a8c2c'),
        'cache-on|n1|b1|seed7|topk-nucleus-t0.8': ('3658805ab1bf3e9f', 'f8a4307b19cd536c'),
        'cache-on|n1|b1|seed2026|plain': ('eb7204d727cad64a', 'f02dcd09aa9cd921'),
        'cache-on|n1|b1|seed2026|nucleus': ('eb7204d727cad64a', 'f02dcd09aa9cd921'),
        'cache-on|n1|b1|seed2026|topk-nucleus-t0.8': ('8e617117c52b27d6', '586cff46f789ce27'),
        'cache-on|n1|b3|seed7|plain': ('5962ac4e2ebf9a43', '6bfc8f82b9f049e5'),
        'cache-on|n1|b3|seed7|nucleus': ('0fce88a0e8017e86', '0bceb5bc3e237b56'),
        'cache-on|n1|b3|seed7|topk-nucleus-t0.8': ('4dffd1d65b282c27', 'e651062564ba5e88'),
        'cache-on|n1|b3|seed2026|plain': ('0d27ac6cb11ab92a', 'c725895256ba8d35'),
        'cache-on|n1|b3|seed2026|nucleus': ('0d27ac6cb11ab92a', 'c725895256ba8d35'),
        'cache-on|n1|b3|seed2026|topk-nucleus-t0.8': ('dfae907f5b79d046', 'd99e584b0c01538f'),
        'cache-on|n10|b1|seed7|plain': ('c8b8536c65f17793', 'b0f09837d9ee9ccb'),
        'cache-on|n10|b1|seed7|nucleus': ('e27e5d08122d0f06', '4a02c3c6f94d1a3a'),
        'cache-on|n10|b1|seed7|topk-nucleus-t0.8': ('417c6d4f1a6802bc', '37662e2b7dc22ee4'),
        'cache-on|n10|b1|seed2026|plain': ('65c5f3c6e986f7d5', '051cba4f87644dca'),
        'cache-on|n10|b1|seed2026|nucleus': ('07eb8e38752399fb', '46c7223c313d2504'),
        'cache-on|n10|b1|seed2026|topk-nucleus-t0.8': ('23f0e30ea8b19b20', '2c934d345d6b816c'),
        'cache-on|n10|b3|seed7|plain': ('8ca22aae05e25a80', 'c54fdd2cd399ca12'),
        'cache-on|n10|b3|seed7|nucleus': ('a6d27ddfcb44e839', 'f72e5a4d1640ef62'),
        'cache-on|n10|b3|seed7|topk-nucleus-t0.8': ('8be6ea9aa3dcd14d', 'e7fd2f8a347b9a11'),
        'cache-on|n10|b3|seed2026|plain': ('f4fad6f4571ba710', '3b0c007ab583b11e'),
        'cache-on|n10|b3|seed2026|nucleus': ('4f9c32a46503e571', '2210b79ac3b0ac02'),
        'cache-on|n10|b3|seed2026|topk-nucleus-t0.8': ('9d572437158b096c', 'a0dfab01885f39ab'),
    },
}


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices())
def test_sampled_paths_match_recorded_digests(device):
    recorded = EXPECTED.get(fingerprint(device))
    if recorded is None:
        pytest.skip(f"no digests recorded for {fingerprint(device)}")
    predictor = small_pair(device)
    mismatches = [case_id(*case) for case in GRID if digests(predictor, *case) != recorded[case_id(*case)]]
    assert not mismatches, f"{len(mismatches)}/{len(GRID)} cases changed on {fingerprint(device)}: {mismatches}"


if __name__ == "__main__":
    for device in devices():
        predictor = small_pair(device)
        print(f"    {fingerprint(device)!r}: {{")
        for case in GRID:
            print(f"        {case_id(*case)!r}: {digests(predictor, *case)!r},")
        print("    },")
