import os
import sys
import json
import time
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from time import gmtime, strftime
import logging
from logging.handlers import RotatingFileHandler
import datetime
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.append('../')
from model import Kronos, KronosTokenizer, KronosPredictor
from kronos_ops.checkpoint_pairing import require_pair
from finetune.utils.training_utils import ValidationSampler, validation_mean
from finetune.utils.exact_resume import ExactResume, json_digest, add_recovery_arguments, apply_recovery_arguments
from finetune.utils.adapters import inject_adapters, export_inference
try:
    from config_loader import CustomFinetuneConfig, training_device
except ImportError:  # Support package-style imports in tests/tools.
    from .config_loader import CustomFinetuneConfig, training_device
try:
    from preprocessing import normalize_window_with_past_stats, load_csv_frame
except ImportError:  # Support package-style imports in tests/tools.
    from .preprocessing import normalize_window_with_past_stats, load_csv_frame
from finetune_csv.multitimeframe import EPOCH_SEED_STRIDE
from finetune.utils.predictor_options import bind_predictor_options, predictor_forward, predictor_autocast, encode_frozen
from finetune.utils.predictor_options import bind_frozen_tokenizer
from finetune.utils.token_cache import build_token_cache, cached_encode


class CustomKlineDataset(Dataset):
    
    def __init__(self, data_path, data_type='train', lookback_window=90, predict_window=10, 
                 clip=5.0, seed=100, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                 split_mode='ratio', train_end_time=None, val_end_time=None, test_end_time=None,
                 data_contract=None, boundary_context=True):
        self.data_path = data_path
        self.data_contract = data_contract
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.data_type = data_type
        self.lookback_window = lookback_window
        self.predict_window = predict_window
        self.window = lookback_window + predict_window + 1
        self.clip = clip
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.split_mode = split_mode
        self.train_end_time = train_end_time
        self.val_end_time = val_end_time
        self.test_end_time = test_end_time
        self.boundary_context = boundary_context
        
        self.feature_list = ['open', 'high', 'low', 'close', 'volume', 'amount']
        self.time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']
        
        self.py_rng = random.Random(seed)
        
        self._load_and_preprocess_data()
        self._split_data_by_time()
        # Built once; __getitem__ slices them. Column-major, as the pandas values were: each column is
        # contiguous, and that decides how the lookback mean and std round.
        self._features = np.asfortranarray(self.data[self.feature_list].to_numpy().astype(np.float32))
        self._stamps = np.asfortranarray(self.data[self.time_feature_list].to_numpy().astype(np.float32))
        
        self.n_samples = max(0, len(self.data) - self.window + 1)
        self.cohort_identity = json_digest({'kind': data_type, 'timestamps': [str(t) for t in self.timestamps],
                                            'window': self.window, 'samples': self.n_samples,
                                            'context_rows': self.context_rows,
                                            'data_contract': self.data_contract,
                                            'quality_report': self.validation_manifest["quality_report"],
                                            'absent_features': self.absent_features})
        if data_type in ('train', 'val') and self.n_samples == 0:
            label = "Validation" if data_type == 'val' else "Training"
            raise ValueError(f"{label} dataset has no complete windows; it needs at least "
                             f"{self.window - self.context_rows} rows after its split boundary")
            
        print(f"[{data_type.upper()}] Data length: {len(self.data)}, Available samples: {self.n_samples}")
    
    def _load_and_preprocess_data(self):
        df = load_csv_frame(self.data_path, self.data_contract)
        self.validation_manifest = df.attrs["validation_manifest"]
        self.source_digest = self.validation_manifest["sha256"]
        self.absent_features = df.attrs["absent_features"]
        self.observed_feature_indices = [i for i, name in enumerate(self.feature_list) if name not in self.absent_features]
        
        self.timestamps = df['timestamps'].copy()
        
        df['minute'] = df['timestamps'].dt.minute
        df['hour'] = df['timestamps'].dt.hour
        df['weekday'] = df['timestamps'].dt.weekday
        df['day'] = df['timestamps'].dt.day
        df['month'] = df['timestamps'].dt.month
        
        self.data = df[self.feature_list + self.time_feature_list].copy()
        
        print(f"Original data time range: {self.timestamps.min()} to {self.timestamps.max()}")
        print(f"Original data total length: {len(df)} records")
    
    def _split_data_by_time(self):
        if self.split_mode == 'time':
            self._split_data_by_explicit_time()
            return
        if self.split_mode != 'ratio':
            raise ValueError("split_mode must be either 'ratio' or 'time'")

        total_length = len(self.data)
        
        train_end = int(total_length * self.train_ratio)
        val_end = int(total_length * (self.train_ratio + self.val_ratio))
        
        if self.data_type == 'train':
            self._take_split(0, train_end)
            print(f"[{self.data_type.upper()}] Training set: first {train_end} time points ({self.train_ratio})")
            print(f"[{self.data_type.upper()}] Training set time range: {self.timestamps.min()} to {self.timestamps.max()}")
        elif self.data_type == 'val':
            self._take_split(train_end, val_end)
            print(f"[{self.data_type.upper()}] Validation set: time points {train_end+1} to {val_end} ({self.val_ratio})")
            print(f"[{self.data_type.upper()}] Validation set time range: {self.timestamps.min()} to {self.timestamps.max()}")
        elif self.data_type == 'test':
            self._take_split(val_end, total_length)
            print(f"[{self.data_type.upper()}] Test set: after time point {val_end+1}")
            print(f"[{self.data_type.upper()}] Test set time range: {self.timestamps.min()} to {self.timestamps.max()}")
        else:
            raise ValueError("data_type must be one of 'train', 'val', or 'test'")
        
        print(f"[{self.data_type.upper()}] Data length after split: {len(self.data)} records "
              f"({self.context_rows} preceding context rows, never scored)")

    def _take_split(self, begin, end):
        """Keep rows [begin, end) and, for validation and test, up to lookback_window rows before them.

        The preceding rows are context only: __getitem__ excludes them from the loss, so every bar after
        the boundary can be a target with its full lookback, and no bar before it is scored.
        boundary_context=False keeps the split to its own rows.
        """
        borrows = self.boundary_context and self.data_type != 'train'
        self.context_rows = min(self.lookback_window, begin) if borrows else 0
        self.data = self.data.iloc[begin - self.context_rows:end].copy()
        self.timestamps = self.timestamps.iloc[begin - self.context_rows:end].copy()

    def _split_data_by_explicit_time(self):
        if self.train_end_time is None or self.val_end_time is None:
            raise ValueError("time split mode requires train_end_time and val_end_time")

        def boundary(value):
            stamp = pd.Timestamp(value)
            timezone = self.timestamps.dt.tz
            if timezone is not None:
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
                else:
                    stamp = stamp.tz_convert(timezone)
            elif stamp.tzinfo is not None:
                raise ValueError("Split boundary timezone differs from naive CSV timestamps")
            return stamp

        train_end = boundary(self.train_end_time)
        val_end = boundary(self.val_end_time)
        test_end = boundary(self.test_end_time) if self.test_end_time is not None else None
        if train_end >= val_end:
            raise ValueError("train_end_time must be before val_end_time")
        if test_end is not None and val_end >= test_end:
            raise ValueError("val_end_time must be before test_end_time")

        if self.data_type == 'train':
            mask = self.timestamps <= train_end
        elif self.data_type == 'val':
            mask = (self.timestamps > train_end) & (self.timestamps <= val_end)
        elif self.data_type == 'test':
            mask = self.timestamps > val_end
            if test_end is not None:
                mask = mask & (self.timestamps <= test_end)
        else:
            raise ValueError("data_type must be one of 'train', 'val', or 'test'")

        # Timestamps are strictly increasing, so the split is one run of positions.
        positions = np.flatnonzero(mask.to_numpy())
        begin, end = (int(positions[0]), int(positions[-1]) + 1) if len(positions) else (0, 0)
        self._take_split(begin, end)
        print(f"[{self.data_type.upper()}] Time split mode: {self.timestamps.min()} to {self.timestamps.max()}")
        print(f"[{self.data_type.upper()}] Data length after split: {len(self.data)} records "
              f"({self.context_rows} preceding context rows, never scored)")
    
    def set_epoch_seed(self, epoch):
        epoch_seed = self.seed + epoch
        self.py_rng.seed(epoch_seed)
        self.current_epoch = epoch
        self._shared_epoch.fill_(epoch)
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        padding = False
        if isinstance(idx, tuple):
            idx, padding = idx
        max_start = len(self._features) - self.window
        if max_start < 0:
            raise ValueError("Data length insufficient to create samples")
        
        if self.data_type == 'train':
            epoch = int(self._shared_epoch.item())
            start_idx = (idx + (epoch + 1) * 104729) % (max_start + 1)
        else:
            start_idx = idx % (max_start + 1)
        
        end_idx = start_idx + self.window
        
        x = self._features[start_idx:end_idx]
        x_stamp = self._stamps[start_idx:end_idx].copy(order='F')
        
        # Normalize with statistics from the historical lookback segment only.
        # Using the full window would leak future target information into the
        # training sample and make validation losses overly optimistic.
        x = normalize_window_with_past_stats(
            x,
            lookback_window=self.lookback_window,
            clip=self.clip,
        )
        
        x_tensor = torch.from_numpy(x)
        x_stamp_tensor = torch.from_numpy(x_stamp)
        
        loss_exclude = torch.full((self.window,), padding, dtype=torch.bool)
        if start_idx < self.context_rows:
            loss_exclude[:self.context_rows - start_idx] = True  # rows before the split boundary
        return x_tensor, x_stamp_tensor, loss_exclude




def setup_logging(exp_name: str, log_dir: str, rank: int = 0) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(f"basemodel_training_rank_{rank}")
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    log_file = os.path.join(log_dir, f"basemodel_training_rank_{rank}.log")
    file_handler = RotatingFileHandler(
        log_file, 
        maxBytes=10*1024*1024,
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    
    console_handler = None
    if rank == 0:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    if console_handler is not None:
        console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    if console_handler is not None:
        logger.addHandler(console_handler)
    
    logger.info(f"=== Basemodel Training Started ===")
    logger.info(f"Experiment Name: {exp_name}")
    logger.info(f"Log Directory: {log_dir}")
    logger.info(f"Rank: {rank}")
    logger.info(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return logger


def create_dataloaders(config):
    if getattr(config, 'multitimeframe_manifest', None) is not None:
        try:
            from .multitimeframe import create_unified_dataloaders
        except ImportError:
            from finetune_csv.multitimeframe import create_unified_dataloaders
        return create_unified_dataloaders(config)
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print("Creating data loaders...")
    
    train_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type='train',
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        split_mode=getattr(config, 'split_mode', 'ratio'),
        train_end_time=getattr(config, 'train_end_time', None),
        val_end_time=getattr(config, 'val_end_time', None),
        test_end_time=getattr(config, 'test_end_time', None),
        data_contract=getattr(config, 'data_contract', None),
    )
    
    val_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type='val',
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed + 1,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        split_mode=getattr(config, 'split_mode', 'ratio'),
        train_end_time=getattr(config, 'train_end_time', None),
        val_end_time=getattr(config, 'val_end_time', None),
        test_end_time=getattr(config, 'test_end_time', None),
        data_contract=getattr(config, 'data_contract', None),
        boundary_context=getattr(config, 'boundary_context', True),
    )
    
    use_ddp = dist.is_available() and dist.is_initialized()
    train_sampler = DistributedSampler(train_dataset, num_replicas=dist.get_world_size() if use_ddp else 1,
                                       rank=dist.get_rank() if use_ddp else 0, shuffle=True, seed=config.seed, drop_last=True)
    val_sampler = ValidationSampler(val_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank()) if use_ddp else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
        sampler=train_sampler,
        generator=torch.Generator().manual_seed(config.seed),
        persistent_workers=getattr(config, 'persistent_workers', False) and config.num_workers > 0,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
        sampler=val_sampler,
        generator=torch.Generator().manual_seed(config.seed + 1),
        persistent_workers=getattr(config, 'persistent_workers', False) and config.num_workers > 0,
    )
    if len(train_loader) == 0:
        raise ValueError("Training split has no complete batch on this rank; supply more bars or explicitly reduce batch_size/window lengths")
    
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Training set size: {len(train_dataset)}, Validation set size: {len(val_dataset)}")
    
    return train_loader, val_loader, train_dataset, val_dataset, train_sampler, val_sampler


def freeze_lower_layers(model, trainable_layers, logger):
    """Keep only the top ``trainable_layers`` blocks plus heads and conditioning trainable; 0 trains everything."""
    if not trainable_layers:
        return
    if type(trainable_layers) is not int or trainable_layers < 0 or trainable_layers > len(model.transformer):
        raise ValueError('trainable_layers must be an integer between 0 and the transformer depth')
    model.requires_grad_(False)
    for module in (*model.transformer[len(model.transformer) - trainable_layers:], model.norm, model.dep_layer,
                   model.head, model.time_emb, getattr(model, 'timeframe_embedding', None)):
        if module is not None:
            module.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Partial fine-tuning: top %d blocks, %d trainable parameters", trainable_layers, trainable)


def build_scheduler(optimizer, config, steps_per_epoch):
    """OneCycle (historical default) or linear warmup to a constant peak; both expose total_steps for exact resume."""
    schedule = getattr(config, 'lr_schedule', 'onecycle')
    total = steps_per_epoch * config.basemodel_epochs
    if schedule == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.predictor_learning_rate, steps_per_epoch=steps_per_epoch,
            epochs=config.basemodel_epochs, pct_start=0.03, div_factor=10)
    if schedule != 'constant':
        raise ValueError("lr_schedule must be 'onecycle' or 'constant'")
    warmup = max(1, round(0.03 * total))

    def factor(step):
        # Same start as OneCycle (peak / 10), then hold the peak until the end.
        return 0.1 + 0.9 * min(step, warmup) / warmup

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scheduler.total_steps = total
    return scheduler


def train_model(model, tokenizer, device, config, save_dir, logger, *, progress_callback=None, stop_requested=None):
    logger.info("Starting training...")
    s1_conditioning = bind_predictor_options(model, config)
    use_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if use_ddp else 0
    world_size = dist.get_world_size() if use_ddp else 1
    
    tokenizer.float().eval().requires_grad_(False)
    bind_frozen_tokenizer(model, tokenizer)
    precision = config.predictor_precision
    train_loader, val_loader, train_dataset, val_dataset, train_sampler, val_sampler = create_dataloaders(config)
    token_cache = build_token_cache(tokenizer, config, (train_dataset, val_dataset))
    selection = None
    if (getattr(config, 'multitimeframe_manifest', None) or {}).get('schema_version') == 3:
        from finetune_csv.forecast_validation import ForecastSelection, deterministic_ce, rank_zero_call
        selection = ForecastSelection(config, model, tokenizer, device, save_dir)
    inject_adapters(model, config)
    if selection is not None and not getattr(config, 'adapter_rank', 0):
        model.requires_grad_(True)
        freeze_lower_layers(model, getattr(config, 'trainable_layers', 0), logger)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.predictor_learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.adam_weight_decay
    )
    scheduler = build_scheduler(optimizer, config, len(train_loader))
    
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        model = DDP(model, device_ids=[local_rank] if torch.device(device).type == 'cuda' else None,
                    output_device=local_rank if torch.device(device).type == 'cuda' else None,
                    find_unused_parameters=False)

    recovery = ExactResume(model, optimizer, scheduler, config, (train_dataset, val_dataset),
                           save_dir, steps_per_epoch=len(train_loader), rank=rank, world_size=world_size,
                           tokenizer=tokenizer, best_dir=os.path.join(save_dir, 'best_model'), training_stage='predictor',
                           progress_callback=progress_callback, stop_requested=stop_requested)
    best_val_loss = recovery.best
    batch_idx_global = recovery.step
    if selection is not None:
        if getattr(config, 'resume_from', None):
            if 'forecast_selection' not in recovery.metrics:
                raise ValueError('Schema3 checkpoint is missing forecast selection state')
            selection.restore(recovery.metrics['forecast_selection'])
            expected_best = selection.report['best_score']
            if best_val_loss != (float('inf') if expected_best is None else expected_best):
                raise ValueError('Checkpoint selection score differs from best artifact state')
        else:
            selection.evaluate(model, tokenizer, epoch=0, step=0)
        if selection.report['stopped_early'] or recovery.epoch >= config.basemodel_epochs:
            recovery.save()
            return best_val_loss

    validation_interval = getattr(config, 'validation_interval_steps', 0) if selection is not None else 0
    if type(validation_interval) is not int or validation_interval < 0:
        raise ValueError('validation_interval_steps must be a nonnegative integer')

    def save_selected():
        model_save_path = os.path.join(save_dir, 'best_model')
        os.makedirs(model_save_path, exist_ok=True)
        export_inference(model, model_save_path)

    for epoch in range(recovery.epoch, config.basemodel_epochs):
        epoch_start_time = time.time()
        model.train()
        
        train_dataset.set_epoch_seed(epoch * EPOCH_SEED_STRIDE)
        val_dataset.set_epoch_seed(0)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        epoch_train_loss = recovery.metrics.get('epoch_train_loss', 0.0) if epoch == recovery.epoch else 0.0
        train_batches = recovery.metrics.get('train_batches', 0) if epoch == recovery.epoch else 0

        for batch_idx, (batch_x, batch_x_stamp, loss_exclude) in recovery.batches(train_loader, epoch):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
            
            token_seq_0, token_seq_1 = cached_encode(tokenizer, batch_x, token_cache)
            
            token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
            token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
            
            loss_exclude = loss_exclude.to(device, non_blocking=True)
            owned_targets = (~loss_exclude[:, 1:]).sum()
            with predictor_autocast(device, precision):
                logits = predictor_forward(model, token_in[0], token_in[1], batch_x_stamp[:, :-1, :],
                                           token_out[0], policy=s1_conditioning)
                if owned_targets.item():
                    loss, _, _ = (model.module if use_ddp else model).head.compute_loss(
                        logits[0], logits[1], token_out[0], token_out[1], padding_mask=loss_exclude[:, 1:])
                else:
                    loss = (logits[0].sum() + logits[1].sum()) * 0.0
            if use_ddp:
                total_targets = owned_targets.detach().clone()
                dist.all_reduce(total_targets, op=dist.ReduceOp.SUM)
                # DDP averages gradients across ranks, including masked padding.
                loss = loss * (owned_targets * world_size / total_targets.clamp_min(1))
            finite_loss = torch.isfinite(loss)
            if use_ddp:
                # Every rank must reach the same decision before collective
                # backward; a rank-local exception can strand its peers.
                finite_loss = finite_loss.to(dtype=torch.int32)
                dist.all_reduce(finite_loss, op=dist.ReduceOp.MIN)
            if not finite_loss.item():
                raise ValueError("Predictor training produced a nonfinite loss on at least one rank")
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_((model.module if use_ddp else model).parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()
            
            epoch_train_loss += loss.item()
            train_batches += 1
            
            if (batch_idx_global + 1) % config.log_interval == 0:
                lr = optimizer.param_groups[0]['lr']
                log_msg = (f"[Epoch {epoch+1}/{config.basemodel_epochs}, Step {batch_idx+1}/{len(train_loader)}] "
                          f"LR: {lr:.6f}, Loss: {loss.item():.4f}")
                logger.info(log_msg)
                if rank == 0:
                    print(log_msg)
            
            batch_idx_global += 1
            if (selection is not None and validation_interval and batch_idx_global % validation_interval == 0
                    and batch_idx + 1 != len(train_loader)):
                # Mid-epoch candidates may be selected; patience still counts completed epochs only.
                if selection.evaluate(model, tokenizer, epoch=epoch + 1, step=batch_idx_global, partial=True):
                    best_val_loss = selection.report['best_score']
                    rank_zero_call(save_selected)
            if recovery.boundary(epoch, batch_idx + 1, batch_idx_global, best_val_loss,
                                 {'epoch_train_loss': epoch_train_loss, 'train_batches': train_batches,
                                  **({'forecast_selection': selection.report} if selection is not None else {})}):
                return best_val_loss
        
        model.eval()
        val_loss = 0.0
        val_targets = 0
        timeframe_losses = {name: [0.0, 0] for name in getattr(val_dataset, 'names', ())}
        if selection is not None:
            validation_error = None
            try:
                val_loss, val_targets, timeframe_losses = deterministic_ce(model, tokenizer, val_loader, device, token_cache=token_cache)
            except Exception as exc:
                validation_error = exc
            recovery._collective_error(validation_error)
        
        with torch.no_grad():
            for batch_x, batch_x_stamp, loss_exclude in (() if selection is not None else val_loader):
                batch_x = batch_x.to(device, non_blocking=True)
                batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
                loss_exclude = loss_exclude.to(device, non_blocking=True)
                
                token_seq_0, token_seq_1 = cached_encode(tokenizer, batch_x, token_cache)
                token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
                token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
                
                logits = predictor_forward(model, token_in[0], token_in[1], batch_x_stamp[:, :-1, :],
                                           token_out[0], policy='teacher_forced')
                owned_targets = (~loss_exclude[:, 1:]).sum().item()
                if owned_targets == 0:
                    continue
                loss, _, _ = (model.module if use_ddp else model).head.compute_loss(
                    logits[0], logits[1], token_out[0], token_out[1],
                    padding_mask=loss_exclude[:, 1:],
                )
                val_loss += loss.item() * owned_targets
                val_targets += owned_targets
                if timeframe_losses:
                    from model.timeframes import TIMEFRAME_NAMES
                    name = TIMEFRAME_NAMES[int(batch_x_stamp[0, 0, -1].item())]
                    timeframe_losses[name][0] += loss.item() * owned_targets
                    timeframe_losses[name][1] += owned_targets
        
        if use_ddp:
            tensor_sum = torch.tensor([epoch_train_loss, train_batches, val_loss, val_targets], dtype=torch.float64, device=device)
            dist.all_reduce(tensor_sum, op=dist.ReduceOp.SUM)
            epoch_train_loss_all = tensor_sum[0].item()
            train_batches_all = int(tensor_sum[1].item())
            val_loss_all = tensor_sum[2].item()
            val_targets_all = int(tensor_sum[3].item())
            avg_train_loss = (epoch_train_loss_all / train_batches_all) if train_batches_all > 0 else 0.0
            avg_val_loss = validation_mean(val_loss_all, val_targets_all)
        else:
            avg_train_loss = epoch_train_loss / train_batches if train_batches > 0 else 0
            avg_val_loss = validation_mean(val_loss, val_targets)
        validation_loss_by_timeframe = {}
        if timeframe_losses:
            totals = torch.tensor(list(timeframe_losses.values()), dtype=torch.float64, device=device)
            if use_ddp:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            from finetune_csv.multitimeframe import macro_validation
            avg_val_loss, validation_loss_by_timeframe = macro_validation(dict(zip(timeframe_losses, totals.tolist())))
            logger.info("Per-timeframe validation loss: %s", validation_loss_by_timeframe)
        
        epoch_time = time.time() - epoch_start_time
        epoch_summary = (f"\n--- Epoch {epoch+1}/{config.basemodel_epochs} Summary ---\n"
                       f"Training Loss: {avg_train_loss:.4f}\n"
                       f"Validation Loss: {avg_val_loss:.4f}\n"
                       f"Epoch Time: {epoch_time:.2f} seconds\n")
        logger.info(epoch_summary)
        if rank == 0:
            print(epoch_summary)
        
        if selection is not None:
            accepted = selection.evaluate(
                model, tokenizer, epoch=epoch + 1, step=batch_idx_global,
                ce={'macro': avg_val_loss, 'per_timeframe': validation_loss_by_timeframe})
            if accepted:
                best_val_loss = selection.report['best_score']
                rank_zero_call(save_selected)
            if selection.report['stopped_early'] or epoch + 1 == config.basemodel_epochs:
                selection.finish()
        elif avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if rank == 0:
                model_save_path = os.path.join(save_dir, "best_model")
                os.makedirs(model_save_path, exist_ok=True)
                export_inference(model, model_save_path)
                save_msg = f"Best model saved to: {model_save_path} (validation loss: {best_val_loss:.4f})"
                logger.info(save_msg)
                print(save_msg)
        if recovery.boundary(epoch + 1, 0, batch_idx_global, best_val_loss,
                             {'train_loss': avg_train_loss, 'validation_loss': avg_val_loss,
                              'validation_loss_by_timeframe': validation_loss_by_timeframe,
                              **({'token_cache': token_cache.stats()} if token_cache is not None else {}),
                              **({'forecast_selection': selection.report} if selection is not None else {})},
                             epoch_end=True):
            return best_val_loss
        if selection is not None and selection.report['stopped_early']:
            return best_val_loss
    
    return best_val_loss


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Kronos Basemodel Fine-tuning Training')
    parser.add_argument('--config', type=str, default=None,
                       help='Configuration file path (default: finetune_csv/configs/config_xauusd.yaml)')
    add_recovery_arguments(parser)
    args = parser.parse_args()
    
    config = apply_recovery_arguments(CustomFinetuneConfig(args.config), args)
    local_weights = config.data_contract is not None
    if local_weights and getattr(config, 'pre_trained_tokenizer', True):
        if not os.path.isdir(config.finetuned_tokenizer_path):
            raise FileNotFoundError(
                "model_paths.finetuned_tokenizer must name an existing local checkpoint "
                "for XAUUSD training; train the tokenizer stage first."
            )
    if 'WORLD_SIZE' in os.environ and not dist.is_initialized():
        from finetune.utils.training_utils import setup_ddp
        setup_ddp()
    device = training_device(config, int(os.environ['LOCAL_RANK']) if dist.is_initialized() else None)
    print(f"Using device: {device}")
    
    os.makedirs(config.basemodel_save_path, exist_ok=True)
    
    log_dir = os.path.join(config.base_save_path, "logs")
    logger = setup_logging(config.exp_name, log_dir, 0)
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    
    logger.info("Loading pretrained model or random initialization...")
    print("Loading pretrained model or random initialization...")
    if getattr(config, 'pre_trained_tokenizer', True):
        tokenizer = KronosTokenizer.from_pretrained(
            config.finetuned_tokenizer_path, local_files_only=local_weights, strict=True
        )
    else:
        print("pre_trained_tokenizer=False, randomly initializing Tokenizer architecture for training")
        cfg_path_tok = os.path.join(config.pretrained_tokenizer_path if hasattr(config, 'pretrained_tokenizer_path') else config.finetuned_tokenizer_path, 'config.json')
        with open(cfg_path_tok, 'r') as f:
            arch_t = json.load(f)
        tokenizer = KronosTokenizer(
            d_in=arch_t.get('d_in', 6),
            d_model=arch_t.get('d_model', 256),
            n_heads=arch_t.get('n_heads', 4),
            ff_dim=arch_t.get('ff_dim', 512),
            n_enc_layers=arch_t.get('n_enc_layers', 4),
            n_dec_layers=arch_t.get('n_dec_layers', 4),
            ffn_dropout_p=arch_t.get('ffn_dropout_p', 0.0),
            attn_dropout_p=arch_t.get('attn_dropout_p', 0.0),
            resid_dropout_p=arch_t.get('resid_dropout_p', 0.0),
            s1_bits=arch_t.get('s1_bits', 10),
            s2_bits=arch_t.get('s2_bits', 10),
            beta=arch_t.get('beta', 0.05),
            gamma0=arch_t.get('gamma0', 1.0),
            gamma=arch_t.get('gamma', 1.1),
            zeta=arch_t.get('zeta', 0.05),
            group_size=arch_t.get('group_size', 4)
        )

    if getattr(config, 'pre_trained_predictor', True):
        model = Kronos.from_pretrained(config.pretrained_predictor_path, strict=True)
    else:
        print("pre_trained_predictor=False, randomly initializing Predictor architecture for training")
        cfg_path = os.path.join(config.pretrained_predictor_path, 'config.json')
        with open(cfg_path, 'r') as f:
            arch = json.load(f)
        model = Kronos(
            s1_bits=arch.get('s1_bits', 10),
            s2_bits=arch.get('s2_bits', 10),
            n_layers=arch.get('n_layers', 12),
            d_model=arch.get('d_model', 832),
            n_heads=arch.get('n_heads', 16),
            ff_dim=arch.get('ff_dim', 2048),
            ffn_dropout_p=arch.get('ffn_dropout_p', 0.2),
            attn_dropout_p=arch.get('attn_dropout_p', 0.0),
            resid_dropout_p=arch.get('resid_dropout_p', 0.2),
            token_dropout_p=arch.get('token_dropout_p', 0.0),
            learn_te=arch.get('learn_te', True)
        )
    
    tokenizer = tokenizer.to(device)
    model = model.to(device)
    require_pair(model, tokenizer, model_source=config.pretrained_predictor_path,
                 tokenizer_source=config.finetuned_tokenizer_path)
    
    model_size = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {model_size:,}")
    print(f"Model parameters: {model_size:,}")
    
    logger.info("=== Training Configuration ===")
    logger.info(f"Data path: {config.data_path}")
    logger.info(f"Lookback window: {config.lookback_window}")
    logger.info(f"Predict window: {config.predict_window}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Learning rate: {config.predictor_learning_rate}")
    logger.info(f"Training epochs: {config.basemodel_epochs}")
    logger.info(f"Device: {device}")
    logger.info(f"Tokenizer path: {config.finetuned_tokenizer_path}")
    logger.info(f"Pretrained model path: {config.pretrained_predictor_path}")
    
    logger.info("Starting fine-tuning training...")
    print("Starting fine-tuning training...")
    best_val_loss = train_model(model, tokenizer, device, config, config.basemodel_save_path, logger)
    
    final_msg = f"Training run ended. Best validation loss: {best_val_loss:.4f}\nCheckpoints: {config.basemodel_save_path}"
    logger.info(final_msg)
    print(final_msg)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
