import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from scripts.bench_ddp_accumulation import physical_device, step
from tests.test_core_numerics import tiny_pair
from tests.test_training_ddp import init_gloo_control


def _rank(rank, rendezvous):
    init_gloo_control(rendezvous, rank)
    try:
        torch.manual_seed(12)
        _, tok = tiny_pair()
        batch = torch.randn(7, 4, 6, generator=torch.Generator().manual_seed(31 + rank))
        arms = []
        for defer in (False, True):
            model = DDP(copy.deepcopy(tok))
            calls = []

            def hook(state, bucket):
                calls.append(1)
                return default_hooks.allreduce_hook(state, bucket)

            model.register_comm_hook(dist.group.WORLD, hook)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            grads, norm = step(model, batch, opt, 3, defer, verify=True)
            assert torch.isfinite(norm) and norm > 0
            arms.append(
                (
                    grads,
                    torch.cat([p.detach().flatten() for p in model.parameters()]),
                    len(calls),
                )
            )
        assert arms[0][2] == 3 and arms[1][2] == 1
        for a, b in zip(arms[0][:2], arms[1][:2]):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_measured_step_matches_sync_each_microbatch(tmp_path):
    mp.spawn(_rank, args=(Path(tmp_path, "rendezvous").as_uri(),), nprocs=2, join=True)


def test_single_rank_rejected_before_cuda_or_nccl(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="exactly two local ranks"):
        physical_device()
