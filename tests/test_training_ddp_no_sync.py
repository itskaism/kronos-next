"""CPU/Gloo control: tokenizer accumulation all-reduces once per optimizer step.

Not a timing measurement; it checks which backward passes synchronize and that
deferring synchronization leaves gradients and parameters unchanged.
"""
import contextlib
import gc
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from tests.test_training_ddp import EpochDataset, FixtureTokenizer, init_gloo_control

BATCH_SIZE = 6
OPTIMIZER_STEPS = 2


def _train(rank, root, pipeline, accumulation_steps, sync_every_microbatch):
    from finetune.utils.exact_resume import file_digest

    if pipeline == 'qlib':
        from finetune import train_tokenizer as trainer
    else:
        from finetune_csv import finetune_tokenizer as trainer
    torch.manual_seed(7)
    model = FixtureTokenizer()
    count = BATCH_SIZE * OPTIMIZER_STEPS
    x = (torch.arange(count * 4 * 2).reshape(count, 4, 2).float() * .37 + rank) % 5
    train = EpochDataset(x, torch.zeros(count, 4, 5), torch.zeros(count, 4, dtype=torch.bool))
    val_x = (torch.arange(8).reshape(1, 4, 2).float() * .7) % 5
    val = EpochDataset(val_x, torch.zeros(1, 4, 5), torch.zeros(1, 4, dtype=torch.bool))
    for name, dataset in [('train', train), ('val', val)]:
        dataset.data_path = Path(root) / f'{name}.input'
        dataset.source_digest = file_digest(dataset.data_path)
        dataset.cohort_identity = name
    # Each rank owns its own rows; the sampler only provides set_epoch.
    train_loader = DataLoader(train, batch_size=BATCH_SIZE,
                              sampler=DistributedSampler(train, num_replicas=1, rank=0, shuffle=False))
    val_loader = DataLoader(val, batch_size=1)

    forward_syncs = []
    no_sync_entries = []
    allreduces = []
    gradients = []

    def wrap(module, **_kwargs):
        wrapped = DistributedDataParallel(module)

        def allreduce_counter(state, bucket):
            allreduces.append(len(forward_syncs))
            return default_hooks.allreduce_hook(state, bucket)

        wrapped.register_comm_hook(None, allreduce_counter)
        wrapped.register_forward_pre_hook(
            lambda ddp, _args: forward_syncs.append(ddp.require_backward_grad_sync) if ddp.training else None)
        deferred = wrapped.no_sync

        @contextlib.contextmanager
        def recorded_no_sync():
            no_sync_entries.append(len(forward_syncs))
            if sync_every_microbatch:
                # Previous behavior: every micro-batch backward all-reduces.
                yield
            else:
                with deferred():
                    yield

        wrapped.no_sync = recorded_no_sync
        return wrapped

    original_clip = torch.nn.utils.clip_grad_norm_

    def record_clip(parameters, max_norm):
        parameters = list(parameters)
        gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in parameters]))
        return original_clip(parameters, max_norm)

    save_dir = str(Path(root) / ('per-microbatch' if sync_every_microbatch else 'per-step'))
    config = dict(batch_size=BATCH_SIZE, accumulation_steps=accumulation_steps,
                  tokenizer_learning_rate=.01, adam_beta1=.9, adam_beta2=.95, adam_weight_decay=0.,
                  epochs=1, tokenizer_epochs=1, log_interval=100)
    torch.nn.utils.clip_grad_norm_ = record_clip
    try:
        if pipeline == 'qlib':
            trainer.create_dataloaders = lambda *_args: (train_loader, val_loader, train, val)
            model = wrap(model)
            trainer.train_model(model, torch.device('cpu'), config, save_dir, None, rank, 2)
            model = model.module
        else:
            trainer.create_dataloaders = lambda *_args: (train_loader, val_loader, train, val, None, None)
            trainer.DDP = wrap
            trainer.train_tokenizer(model, torch.device('cpu'), SimpleNamespace(**config), save_dir,
                                    logging.getLogger(f'no-sync-{pipeline}-{rank}'))
    finally:
        torch.nn.utils.clip_grad_norm_ = original_clip
    parameters = torch.cat([p.detach().flatten() for p in model.parameters()])
    return SimpleNamespace(forward_syncs=forward_syncs, no_sync_entries=no_sync_entries,
                           allreduces=allreduces, gradients=gradients, parameters=parameters)


def _rank(rank, rendezvous, root, pipeline, accumulation_steps):
    init_gloo_control(rendezvous, rank)
    try:
        before = _train(rank, root, pipeline, accumulation_steps, sync_every_microbatch=True)
        after = _train(rank, root, pipeline, accumulation_steps, sync_every_microbatch=False)
        microbatches = accumulation_steps * OPTIMIZER_STEPS
        # The micro-batch that ends in the optimizer step never enters no_sync.
        stepping = [accumulation_steps * (step + 1) for step in range(OPTIMIZER_STEPS)]
        entered = [index for index in range(microbatches) if index + 1 not in stepping]
        assert after.no_sync_entries == entered
        assert after.forward_syncs == [index + 1 in stepping for index in range(microbatches)]
        # One gradient bucket: one all-reduce per optimizer step instead of one per micro-batch.
        assert after.allreduces == stepping
        assert before.allreduces == list(range(1, microbatches + 1))
        assert before.forward_syncs == [True] * microbatches

        assert len(after.gradients) == len(before.gradients) == OPTIMIZER_STEPS
        for deferred, synced in zip(after.gradients, before.gradients):
            torch.testing.assert_close(deferred, synced, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(after.parameters, before.parameters, rtol=1e-6, atol=1e-7)
        gathered = [torch.empty_like(after.parameters) for _ in range(2)]
        dist.all_gather(gathered, after.parameters)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        # Drain tensor collectives on both ranks before Gloo worker teardown.
        dist.barrier()
    finally:
        # The wrapped models sit in reference cycles through their recording hooks. Free them, and
        # their reducers, while the process group still exists; a reducer that outlives the group
        # can abort the process at exit.
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.parametrize('pipeline', ['qlib', 'csv'])
@pytest.mark.parametrize('accumulation_steps', [1, 3])
def test_tokenizer_accumulation_all_reduces_once_per_optimizer_step(tmp_path, pipeline, accumulation_steps):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Gloo is required for the CPU DDP control')
    for name in ('train', 'val'):
        (tmp_path / f'{name}.input').write_text(f'{pipeline}:{name}:{accumulation_steps}')
    rendezvous = (tmp_path / 'rendezvous').as_uri()
    mp.spawn(_rank, args=(rendezvous, str(tmp_path), pipeline, accumulation_steps), nprocs=2, join=True)
