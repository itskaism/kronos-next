"""Compare tokenizer gradient accumulation on two physical GPUs selected by torchrun."""

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from finetune.utils.training_utils import accumulating_microbatches, microbatch_slices
from model import KronosTokenizer


ROOT = Path(__file__).resolve().parents[1]


def physical_device():
    if any(os.environ.get(key) != "2" for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        raise ValueError("use torchrun with exactly two local ranks on one host")
    rank = int(os.environ["LOCAL_RANK"])
    if (
        rank not in (0, 1)
        or int(os.environ["RANK"]) != rank
        or torch.cuda.device_count() != 2
    ):
        raise ValueError("expose exactly two CUDA devices, one per local rank")
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    )
    whole = {
        u.lower().removeprefix("gpu-")
        for u in listing.splitlines()
        if u.startswith("GPU-")
    }
    props = torch.cuda.get_device_properties(rank)
    uid = str(props.uuid).lower().removeprefix("gpu-")
    if uid not in whole:
        raise ValueError(
            "CUDA device is not a full physical GPU reported by nvidia-smi"
        )
    return rank, uid, props.name


def step(model, batch, optimizer, accumulation, defer, *, verify=False):
    parts = (
        accumulating_microbatches(model, len(batch), accumulation)
        if defer
        else (
            (s, contextlib.nullcontext())
            for s in microbatch_slices(len(batch), accumulation)
        )
    )
    optimizer.zero_grad(set_to_none=True)
    for sl, ctx in parts:
        with ctx:
            x = batch[sl]
            (pre, recon), bsq, _, _ = model(x)
            loss = (F.mse_loss(pre, x) + F.mse_loss(recon, x) + bsq) * 0.5
            (loss * (len(x) / len(batch))).backward()
    params = [p for p in model.parameters() if p.grad is not None]
    gradients = (
        torch.cat([p.grad.detach().flatten() for p in params]).cpu() if verify else None
    )
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
    optimizer.step()
    return gradients, norm


def benchmark(tokenizer, batch, device, accumulation, warmup, steps):
    def arm(defer, verify):
        torch.manual_seed(75 + dist.get_rank())
        model = DDP(
            copy.deepcopy(tokenizer).to(device).train(), device_ids=[device.index]
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        if verify:
            counts = []

            def count(state, bucket):
                counts.append(bucket.buffer().numel())
                return default_hooks.allreduce_hook(state, bucket)

            model.register_comm_hook(dist.group.WORLD, count)
            grads, _ = step(model, batch, opt, accumulation, defer, verify=True)
            params = torch.cat([p.detach().flatten() for p in model.parameters()]).cpu()
            return grads, params, len(counts)
        for _ in range(warmup):
            step(model, batch, opt, accumulation, defer)
        torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter()
        for _ in range(steps):
            _, norm = step(model, batch, opt, accumulation, defer)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if not torch.isfinite(norm):
            raise ValueError("nonfinite gradient norm; refusing timing")
        times = torch.tensor(elapsed, device=device, dtype=torch.float64)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        return times.item() / steps

    g0, p0, normal = arm(False, True)
    g1, p1, deferred = arm(True, True)
    for a, b in ((g0, g1), (p0, p1)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    if not 0 < deferred < normal:
        raise ValueError(
            "verification did not observe fewer gradient bucket reductions"
        )
    control = {
        "always_sync_bucket_reductions": normal,
        "deferred_bucket_reductions": deferred,
        "gradient_max_abs_diff": (g0 - g1).abs().max().item(),
        "parameter_max_abs_diff": (p0 - p1).abs().max().item(),
    }
    order = (False, True, True, False)
    trials = [
        {"arm": "deferred" if mode else "always_sync", "sec_per_step": arm(mode, False)}
        for mode in order
    ]
    return control, trials


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer-dir", type=Path, required=True)
    cli.add_argument(
        "--batch", type=int, default=16, help="examples per rank per optimizer step"
    )
    cli.add_argument("--context", type=int, default=64)
    cli.add_argument("--accumulation", type=int, default=4)
    cli.add_argument("--warmup", type=int, default=3)
    cli.add_argument("--steps", type=int, default=10)
    a = cli.parse_args()
    if not (2 <= a.accumulation <= a.batch and min(a.warmup, a.context, a.steps) >= 1):
        cli.error(
            "require 2 <= accumulation <= batch and positive context/warmup/steps"
        )
    rank, uid, name = physical_device()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", device_id=device, timeout=datetime.timedelta(minutes=3)
    )
    try:
        peers = [None, None]
        dist.all_gather_object(peers, (uid, name))
        if len({u for u, _ in peers}) != 2:
            raise ValueError("both ranks selected the same physical GPU")
        manifest = json.loads((ROOT / "evidence/checkpoint-manifest.json").read_text())
        art = next(a for a in manifest["artifacts"] if a["role"] == "tokenizer")
        for f in art["files"]:
            if f["path"] in ("config.json", "model.safetensors"):
                with (a.tokenizer_dir / f["path"]).open("rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != f["sha256"]:
                        raise ValueError("tokenizer artifact SHA-256 mismatch")
        tok = KronosTokenizer.from_pretrained(
            str(a.tokenizer_dir.resolve()), strict=True
        )
        batch = torch.randn(
            a.batch,
            a.context,
            6,
            device=device,
            generator=torch.Generator(device=device).manual_seed(166 + rank),
        )
        control, trials = benchmark(
            tok, batch, device, a.accumulation, a.warmup, a.steps
        )
        controls = [None, None]
        dist.all_gather_object(controls, control)
        if rank == 0:
            version = torch.cuda.nccl.version()
            report = {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "nccl": version,
                "devices": [n for _, n in peers],
                "tokenizer_commit": art["revision"],
                "batch_per_rank": a.batch,
                "context": a.context,
                "accumulation": a.accumulation,
                "warmup_steps": a.warmup,
                "timed_steps": a.steps,
                "rank_controls": controls,
                "trials": trials,
                "median_sec_per_step": {
                    name: statistics.median(
                        t["sec_per_step"] for t in trials if t["arm"] == name
                    )
                    for name in ("always_sync", "deferred")
                },
            }
            print(json.dumps(report, allow_nan=False))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
