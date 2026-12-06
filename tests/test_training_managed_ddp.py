"""CPU/Gloo collective-failure control; not CUDA training acceptance evidence."""
from datetime import timedelta
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from tests.test_training_ddp import EpochDataset, FixtureEncoder, FixturePredictor, init_gloo_control


def _nonfinite_rank(rank, rendezvous, root):
    init_gloo_control(rendezvous, rank, timeout=timedelta(seconds=20))
    try:
        from finetune.utils.exact_resume import file_digest
        from finetune_csv import finetune_base_model as trainer
        torch.manual_seed(17)
        x = torch.arange(32).reshape(4, 4, 2).float() % 8
        dataset = EpochDataset(x, torch.zeros(4, 4, 5), torch.zeros(4, 4, dtype=torch.bool))
        dataset.data_path = Path(root) / "source.bin"
        dataset.source_digest = file_digest(dataset.data_path)
        dataset.cohort_identity = "fixed-finite-control"
        loader = DataLoader(dataset, batch_size=2)
        trainer.create_dataloaders = lambda _config: (loader, loader, dataset, dataset, None, None)
        trainer.DDP = lambda model, **_kwargs: DistributedDataParallel(model)
        model = FixturePredictor()
        original = model.head.compute_loss

        def objective(*args, **kwargs):
            loss, first, second = original(*args, **kwargs)
            return (loss * float("nan") if rank == 1 else loss), first, second

        model.head.compute_loss = objective
        config = SimpleNamespace(predictor_learning_rate=.01, adam_beta1=.9, adam_beta2=.95,
                                 adam_weight_decay=0., basemodel_epochs=1, log_interval=100)
        try:
            trainer.train_model(model, FixtureEncoder(), torch.device("cpu"), config,
                                str(Path(root) / "run"), logging.getLogger(__name__))
        except ValueError as exc:
            if "nonfinite loss on at least one rank" not in str(exc):
                raise
            (Path(root) / f"rank-{rank}.result").write_text("collective rejection before backward")
        else:
            raise AssertionError("A nonfinite rank must abort every rank")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_one_nonfinite_rank_collectively_rejects_before_backward(tmp_path):
    (tmp_path / "source.bin").write_bytes(b"fixed fixture")
    rendezvous = "file://" + str(tmp_path / "rendezvous")
    mp.spawn(_nonfinite_rank, args=(rendezvous, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        assert (tmp_path / f"rank-{rank}.result").read_text() == "collective rejection before backward"
