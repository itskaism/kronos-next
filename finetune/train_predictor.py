import os
import sys
import time
from time import gmtime, strftime
import torch.distributed as dist
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP


# Ensure project root is in path
sys.path.append('../')
from finetune.config import Config
from finetune.dataset import QlibDataset
from model.kronos import KronosTokenizer, Kronos
from kronos_ops.checkpoint_pairing import published_pair_problem, require_pair
# Import shared utilities
from finetune.utils.training_utils import (
    setup_ddp,
    cleanup_ddp,
    set_seed,
    get_model_size,
    format_time,
    ValidationSampler,
    validation_mean,
)
from finetune.utils.exact_resume import ExactResume, qlib_cli_config
from finetune.utils.adapters import inject_adapters, export_inference
from finetune.utils.predictor_options import bind_predictor_options, predictor_forward, predictor_autocast, encode_frozen
from finetune.utils.predictor_options import bind_frozen_tokenizer
from finetune.utils.token_cache import build_token_cache, cached_encode


def create_dataloaders(config: dict, rank: int, world_size: int):
    """
    Creates and returns distributed dataloaders for training and validation.

    Args:
        config (dict): A dictionary of configuration parameters.
        rank (int): The global rank of the current process.
        world_size (int): The total number of processes.

    Returns:
        tuple: (train_loader, val_loader, train_dataset, valid_dataset).
    """
    print(f"[Rank {rank}] Creating distributed dataloaders...")
    train_dataset = QlibDataset('train', config)
    valid_dataset = QlibDataset('val', config)
    print(f"[Rank {rank}] Train dataset size: {len(train_dataset)}, Validation dataset size: {len(valid_dataset)}")

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True,
                                       seed=config['seed'], drop_last=True)
    val_sampler = ValidationSampler(valid_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], sampler=train_sampler,
        num_workers=config.get('num_workers', 2), pin_memory=True, drop_last=True,
        generator=torch.Generator().manual_seed(config['seed']),
        persistent_workers=config.get('persistent_workers', False) and config.get('num_workers', 2) > 0,
    )
    val_loader = DataLoader(
        valid_dataset, batch_size=config['batch_size'], sampler=val_sampler,
        num_workers=config.get('num_workers', 2), pin_memory=True, drop_last=False,
        generator=torch.Generator().manual_seed(config['seed'] + 1),
        persistent_workers=config.get('persistent_workers', False) and config.get('num_workers', 2) > 0,
    )
    return train_loader, val_loader, train_dataset, valid_dataset


def train_model(model, tokenizer, device, config, save_dir, logger, rank, world_size):
    """
    The main training and validation loop for the predictor.
    """
    start_time = time.time()
    s1_conditioning = bind_predictor_options(model, config)
    tokenizer.float().eval().requires_grad_(False)
    bind_frozen_tokenizer(model, tokenizer)
    precision = config['predictor_precision']
    if rank == 0:
        effective_bs = config['batch_size'] * world_size
        print(f"Effective BATCHSIZE per GPU: {config['batch_size']}, Total: {effective_bs}")

    train_loader, val_loader, train_dataset, valid_dataset = create_dataloaders(config, rank, world_size)
    token_cache = build_token_cache(tokenizer, config, (train_dataset, valid_dataset))

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config['predictor_learning_rate'],
        betas=(config['adam_beta1'], config['adam_beta2']),
        weight_decay=config['adam_weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config['predictor_learning_rate'],
        steps_per_epoch=len(train_loader), epochs=config['epochs'],
        pct_start=0.03, div_factor=10
    )

    recovery = ExactResume(model, optimizer, scheduler, config, (train_dataset, valid_dataset),
                           save_dir, steps_per_epoch=len(train_loader), rank=rank, world_size=world_size,
                           tokenizer=tokenizer, best_dir=os.path.join(save_dir, 'checkpoints', 'best_model'),
                           training_stage='predictor')
    best_val_loss = recovery.best
    dt_result = {}
    batch_idx_global = recovery.step

    for epoch_idx in range(recovery.epoch, config['epochs']):
        epoch_start_time = time.time()
        model.train()
        train_loader.sampler.set_epoch(epoch_idx)

        train_dataset.set_epoch_seed(epoch_idx * 10000)
        valid_dataset.set_epoch_seed(0)

        for i, (batch_x, batch_x_stamp, loss_exclude) in recovery.batches(train_loader, epoch_idx):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
            loss_exclude = loss_exclude.to(device, non_blocking=True)

            # Tokenize input data on-the-fly
            token_seq_0, token_seq_1 = cached_encode(tokenizer, batch_x, token_cache)

            # Prepare inputs and targets for the language model
            token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
            token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]

            # Forward pass and loss calculation
            with predictor_autocast(device, precision):
                logits = predictor_forward(model, token_in[0], token_in[1], batch_x_stamp[:, :-1, :],
                                           token_out[0], policy=s1_conditioning)
                loss, s1_loss, s2_loss = model.module.head.compute_loss(
                    logits[0], logits[1], token_out[0], token_out[1],
                    padding_mask=loss_exclude[:, 1:],
                )

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()

            # Logging (Master Process Only)
            if rank == 0 and (batch_idx_global + 1) % config['log_interval'] == 0:
                lr = optimizer.param_groups[0]['lr']
                print(
                    f"[Rank {rank}, Epoch {epoch_idx + 1}/{config['epochs']}, Step {i + 1}/{len(train_loader)}] "
                    f"LR {lr:.6f}, Loss: {loss.item():.4f}"
                )
            if rank == 0 and logger:
                lr = optimizer.param_groups[0]['lr']
                logger.log_metric('train_predictor_loss_batch', loss.item(), step=batch_idx_global)
                logger.log_metric('train_S1_loss_each_batch', s1_loss.item(), step=batch_idx_global)
                logger.log_metric('train_S2_loss_each_batch', s2_loss.item(), step=batch_idx_global)
                logger.log_metric('predictor_learning_rate', lr, step=batch_idx_global)

            batch_idx_global += 1
            if recovery.boundary(epoch_idx, i + 1, batch_idx_global, best_val_loss):
                return {'best_val_loss': None if best_val_loss == float('inf') else best_val_loss,
                        'stopped': True, 'optimizer_steps': batch_idx_global}

        # --- Validation Loop ---
        model.eval()
        tot_val_loss_sum_rank = 0.0
        val_targets_processed_rank = 0
        with torch.no_grad():
            for batch_x, batch_x_stamp, loss_exclude in val_loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
                loss_exclude = loss_exclude.to(device, non_blocking=True)

                token_seq_0, token_seq_1 = cached_encode(tokenizer, batch_x, token_cache)
                token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
                token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]

                logits = predictor_forward(model, token_in[0], token_in[1], batch_x_stamp[:, :-1, :],
                                           token_out[0], policy='teacher_forced')
                owned_targets = (~loss_exclude[:, 1:]).sum().item()
                # Padding ranks still execute the DDP forward collective.
                if owned_targets == 0:
                    continue
                val_loss, _, _ = model.module.head.compute_loss(
                    logits[0], logits[1], token_out[0], token_out[1],
                    padding_mask=loss_exclude[:, 1:],
                )
                tot_val_loss_sum_rank += val_loss.item() * owned_targets
                val_targets_processed_rank += owned_targets

        # Reduce validation metrics
        val_loss_sum_tensor = torch.tensor(tot_val_loss_sum_rank, device=device)
        val_targets_tensor = torch.tensor(val_targets_processed_rank, device=device)
        dist.all_reduce(val_loss_sum_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_targets_tensor, op=dist.ReduceOp.SUM)

        avg_val_loss = validation_mean(val_loss_sum_tensor.item(), val_targets_tensor.item())

        # --- End of Epoch Summary & Checkpointing (Master Process Only) ---
        if rank == 0:
            print(f"\n--- Epoch {epoch_idx + 1}/{config['epochs']} Summary ---")
            print(f"Validation Loss: {avg_val_loss:.4f}")
            print(f"Time This Epoch: {format_time(time.time() - epoch_start_time)}")
            print(f"Total Time Elapsed: {format_time(time.time() - start_time)}\n")
            if logger:
                logger.log_metric('val_predictor_loss_epoch', avg_val_loss, epoch=epoch_idx)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                save_path = f"{save_dir}/checkpoints/best_model"
                export_inference(model, save_path)
                print(f"Best model saved to {save_path} (Val Loss: {best_val_loss:.4f})")

        dist.barrier()
        # Synchronize checkpoint-selection state as well as model/optimizer state.
        best = torch.tensor(best_val_loss, dtype=torch.float64, device=device)
        dist.broadcast(best, src=0)
        best_val_loss = best.item()
        recovery.boundary(epoch_idx + 1, 0, batch_idx_global, best_val_loss,
                          {'token_cache': token_cache.stats()} if token_cache is not None else {}, epoch_end=True)

    dt_result['best_val_loss'] = best_val_loss
    if token_cache is not None:
        dt_result['token_cache'] = token_cache.stats()
    return dt_result


def main(config: dict):
    """Main function to orchestrate the DDP training process."""
    rank, world_size, local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(config['seed'], rank)

    save_dir = os.path.join(config['save_path'], config['predictor_save_folder_name'])

    # Logger and summary setup (master process only)
    comet_logger, master_summary = None, {}
    if rank == 0:
        os.makedirs(os.path.join(save_dir, 'checkpoints'), exist_ok=True)
        master_summary = {
            'start_time': strftime("%Y-%m-%dT%H-%M-%S", gmtime()),
            'save_directory': save_dir,
            'world_size': world_size,
        }
        if config['use_comet']:
            import comet_ml

            comet_logger = comet_ml.Experiment(
                api_key=config['comet_config']['api_key'],
                project_name=config['comet_config']['project_name'],
                workspace=config['comet_config']['workspace'],
            )
            comet_logger.add_tag(config['comet_tag'])
            comet_logger.set_name(config['comet_name'])
            comet_logger.log_parameters(config)
            print("Comet Logger Initialized.")

    dist.barrier()

    # Model Initialization
    tokenizer = KronosTokenizer.from_pretrained(config['finetuned_tokenizer_path'], strict=True)
    tokenizer.eval().to(device)

    model = Kronos.from_pretrained(config['pretrained_predictor_path'], strict=True)
    model.to(device)
    # The fine-tuned tokenizer is a local directory, so the released names are compared on the
    # pretrained pair the configuration starts from.
    problem = published_pair_problem(config['pretrained_predictor_path'], config.get('pretrained_tokenizer_path'))
    if problem:
        raise ValueError(problem)
    require_pair(model, tokenizer, model_source=config['pretrained_predictor_path'],
                 tokenizer_source=config['finetuned_tokenizer_path'])
    inject_adapters(model, config)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    if rank == 0:
        print(f"Predictor Model Size: {get_model_size(model.module)}")

    # Start Training
    dt_result = train_model(
        model, tokenizer, device, config, save_dir, comet_logger, rank, world_size
    )

    if rank == 0:
        master_summary['final_result'] = dt_result
        from kronos_ops.local_io import serialize_json_strict

        summary_json = serialize_json_strict(
            master_summary, label='training summary', indent=4
        )
        with open(os.path.join(save_dir, 'summary.json'), 'w') as f:
            f.write(summary_json)
        print('Training finished. Summary file saved.')
        if comet_logger: comet_logger.end()

    cleanup_ddp()


if __name__ == '__main__':
    # Usage: torchrun --standalone --nproc_per_node=NUM_GPUS train_predictor.py
    if "WORLD_SIZE" not in os.environ:
        raise RuntimeError("This script must be launched with `torchrun`.")

    main(qlib_cli_config(Config()))
