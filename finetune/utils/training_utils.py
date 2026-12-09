import contextlib
import os
import math
import random
import datetime
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

DDP_TIMEOUT_ENV = "KRONOS_DDP_TIMEOUT_MINUTES"
DDP_TIMEOUT_MINUTES = 120.0


def ddp_collective_timeout() -> datetime.timedelta:
    """How long one collective may wait before the backend aborts the job.

    PyTorch's default for NCCL is ten minutes. In these trainers the other ranks wait inside a broadcast
    while rank 0 forecasts the validation cohort (``finetune_csv.forecast_validation.rank_zero_call``), which
    can take longer on a large cohort: the default would abort a healthy run. Two hours unless
    ``KRONOS_DDP_TIMEOUT_MINUTES`` names another positive number of minutes.
    """
    raw = os.environ.get(DDP_TIMEOUT_ENV, "").strip()
    try:
        minutes = float(raw) if raw else DDP_TIMEOUT_MINUTES
    except ValueError:
        minutes = math.nan
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError(f"{DDP_TIMEOUT_ENV} must be a positive number of minutes, got {raw!r}")
    return datetime.timedelta(minutes=minutes)


class ValidationSampler(DistributedSampler):
    """Equal forward counts across ranks, with unscored padding replicas."""

    def __init__(self, dataset, num_replicas, rank):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=False)

    def __iter__(self):
        size = len(self.dataset)
        for position in range(self.rank, self.total_size, self.num_replicas):
            yield position % size, position >= size


def training_data_loaders(train_dataset, val_dataset, *, batch_size, seed, num_workers,
                          persistent_workers=False, world_size=1, rank=0,
                          distributed_validation=True):
    """Shared sampler/loader policy for the CSV and Qlib training pipelines.

    Training drops incomplete rank and batch tails, with a private seeded loader
    generator. Validation keeps every owned target and masks DDP padding through
    ``ValidationSampler``. The caller chooses whether validation is distributed;
    single-process CSV validation historically uses no sampler.
    """
    if getattr(train_dataset, "sampling_report", None) is not None and len(train_dataset) % (batch_size * world_size):
        raise ValueError("total training quota must be divisible by batch_size * world_size; no tail may be dropped")
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=seed, drop_last=True)
    val_sampler = ValidationSampler(val_dataset, num_replicas=world_size, rank=rank) if distributed_validation else None
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                  persistent_workers=persistent_workers and num_workers > 0)
    train_loader = DataLoader(train_dataset, sampler=train_sampler, shuffle=False, drop_last=True,
                              generator=torch.Generator().manual_seed(seed), **common)
    val_loader = DataLoader(val_dataset, sampler=val_sampler, shuffle=False, drop_last=False,
                            generator=torch.Generator().manual_seed(seed + 1), **common)
    return train_loader, val_loader, train_sampler, val_sampler


def masked_reconstruction_loss(prediction, target, loss_exclude):
    """Mean squared error over owned rows only (True excludes loss)."""
    selected = ~loss_exclude
    errors = (prediction[selected] - target[selected]).square()
    return errors.sum() / max(errors.numel(), 1)


def validation_mean(loss_sum, owned_target_count):
    """Fail closed only after the global validation ownership reduction."""
    if owned_target_count <= 0:
        raise ValueError("Validation has no owned targets; refusing checkpoint selection")
    return loss_sum / owned_target_count


def microbatch_slices(batch_size, accumulation_steps):
    """Partition every sample exactly once, rejecting empty microbatches."""
    if not isinstance(accumulation_steps, int) or not 1 <= accumulation_steps <= batch_size:
        raise ValueError("accumulation_steps must be between 1 and the actual batch size")
    return tuple(
        slice(i * batch_size // accumulation_steps, (i + 1) * batch_size // accumulation_steps)
        for i in range(accumulation_steps)
    )


def accumulating_microbatches(model, batch_size, accumulation_steps):
    """Yield ``(slice, context)`` per micro-batch; run its forward and backward inside ``context``.

    Under DDP, every micro-batch except the last runs in ``model.no_sync()``, so
    the accumulated gradients are all-reduced once, by the backward pass of the
    micro-batch that ends in the optimizer step. Other models get a null context.
    """
    slices = microbatch_slices(batch_size, accumulation_steps)
    defer_sync = isinstance(model, DistributedDataParallel)
    last = len(slices) - 1
    for index, batch_slice in enumerate(slices):
        yield batch_slice, model.no_sync() if defer_sync and index < last else contextlib.nullcontext()


def setup_ddp():
    """
    Initializes the distributed data parallel environment.

    This function relies on environment variables set by `torchrun` or a similar
    launcher. It initializes the process group and sets the CUDA device for the
    current process.

    Returns:
        tuple: A tuple containing (rank, world_size, local_rank).
    """
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable")

    dist.init_process_group(backend="nccl", timeout=ddp_collective_timeout())
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    print(
        f"[DDP Setup] Global Rank: {rank}/{world_size}, "
        f"Local Rank (GPU): {local_rank} on device {torch.cuda.current_device()}"
    )
    return rank, world_size, local_rank


def cleanup_ddp():
    """Cleans up the distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int, rank: int = 0):
    """
    Sets the random seed for reproducibility across all relevant libraries.

    Args:
        seed (int): The base seed value.
        rank (int): The process rank, used to ensure different processes have
                    different seeds, which can be important for data loading.
    """
    seed_libraries(seed + rank)


def seed_libraries(seed: int):
    """Seed Python, NumPy and PyTorch, retaining the trainers' CUDA determinism policy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # The two lines below can impact performance, so they are often
        # reserved for final experiments where reproducibility is critical.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def format_parameter_count(total_params: int) -> str:
    """Human-readable parameter count such as "49", "50.5K", "7.1M" or "175.0B".

    The unit steps up when one decimal of the smaller unit would print "1000.0".
    """
    if total_params < 1000:
        return str(int(total_params))
    for scale, unit in ((1e3, "K"), (1e6, "M")):
        if round(total_params / scale, 1) < 1000:
            return f"{total_params / scale:.1f}{unit}"
    return f"{total_params / 1e9:.1f}B"


def get_model_size(model: torch.nn.Module) -> str:
    """Number of trainable parameters of a model as a human-readable string."""
    return format_parameter_count(sum(p.numel() for p in model.parameters() if p.requires_grad))


def reduce_tensor(tensor: torch.Tensor, world_size: int, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """
    Reduces a tensor's value across all processes in a distributed setup.

    Args:
        tensor (torch.Tensor): The tensor to be reduced.
        world_size (int): The total number of processes.
        op (dist.ReduceOp, optional): The reduction operation (SUM, AVG, etc.).
                                      Defaults to dist.ReduceOp.SUM.

    Returns:
        torch.Tensor: The reduced tensor, which will be identical on all processes.
    """
    rt = tensor.clone()
    dist.all_reduce(rt, op=op)
    # Note: `dist.ReduceOp.AVG` is available in newer torch versions.
    # For compatibility, manual division is sometimes used after a SUM.
    if op == dist.ReduceOp.AVG:
        rt /= world_size
    return rt


def format_time(seconds: float) -> str:
    """
    Formats a duration in seconds into a human-readable H:M:S string.

    Args:
        seconds (float): The total seconds.

    Returns:
        str: The formatted time string (e.g., "0:15:32").
    """
    return str(datetime.timedelta(seconds=int(seconds)))
