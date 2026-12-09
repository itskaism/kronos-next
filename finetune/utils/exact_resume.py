"""Content-bound optimizer-boundary recovery; checkpoint loading is weights-only.

SHA-256 detects corruption, not an adversary able to replace both manifest and
payload. Keep checkpoint directories trusted. There is no unsafe deserialization
fallback for checkpoints.
"""
import hashlib
import shutil
import io
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def architecture_identity(model):
    if model is None:
        return None
    return [{'name': name, 'type': f'{type(module).__module__}.{type(module).__qualname__}',
             'settings': {key: value for key, value in vars(module).items()
                          if not key.startswith('_') and key != 'training'
                          and (value is None or type(value) in (str, int, float, bool))}}
            for name, module in model.named_modules()]


def unwrap(model):
    return model.module if hasattr(model, 'module') else model


def rng_state():
    np_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [np_state[0], torch.from_numpy(np_state[1].astype(np.int64)), *np_state[2:]],
            'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


# Operational changes are permitted; all resolved training/data settings stay bound.
_OPERATIONAL = {'resume_from', 'checkpoint_interval', 'stop_after_step', 'save_path', 'base_save_path',
                'basemodel_save_path', 'tokenizer_save_path', 'tokenizer_best_model_path', 'basemodel_best_model_path',
                'predictor_save_folder_name', 'tokenizer_save_folder_name', 'log_interval', 'loader',
                'train_tokenizer', 'train_basemodel', 'skip_existing',
                'use_comet', 'comet_config', 'comet_tag', 'comet_name', 'experiment_description', 'experiment_name', 'exp_name'}
# Options added after exact resume shipped are bound only when they differ from the
# value that reproduces earlier training, so runs started without them still resume.
_LEGACY_DEFAULTS = {'s1_conditioning': 'sampled', 'predictor_precision': 'fp32',
                    'adapter_targets': None, 'adapter_layers': None}


def read_checkpoint_manifest(directory):
    directory = Path(directory)
    if (directory / 'latest.json').exists():
        pointer = json.loads((directory / 'latest.json').read_text())
        name = pointer['checkpoint']
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Invalid checkpoint pointer')
        directory = directory / name
    return directory, json.loads((directory / 'manifest.json').read_text())


class ExactResume:
    def __init__(self, model, optimizer, scheduler, config, datasets, save_dir, *, steps_per_epoch, rank=0, world_size=1, tokenizer=None, best_dir=None, training_stage=None, progress_callback=None, stop_requested=None):
        device = next(unwrap(model).parameters()).device
        cfg = dict(config if isinstance(config, dict) else vars(config))
        self.interval = cfg.get('checkpoint_interval', 0)
        self.stop = cfg.get('stop_after_step', 0)
        self.progress_callback = progress_callback
        self.stop_requested = stop_requested
        if world_size != 1 and (progress_callback is not None or stop_requested is not None):
            raise ValueError('Managed callbacks require a single training process')
        for name, value in [('checkpoint_interval', self.interval), ('stop_after_step', self.stop)]:
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        self.model, self.optimizer, self.scheduler = unwrap(model), optimizer, scheduler
        self.rank, self.world_size = rank, world_size
        if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
            raise ValueError('Training requires at least one complete batch per rank')
        self.steps_per_epoch = steps_per_epoch
        self.root = Path(save_dir) / 'resume'
        self.best_dir = Path(best_dir) if best_dir is not None else None
        data = []
        for dataset in datasets:
            sources = getattr(dataset, 'source_files', None)
            if sources is None:
                current = file_digest(dataset.data_path)
            else:
                digests = [file_digest(path) for path, _ in sources]
                if digests != [expected for _, expected in sources]:
                    raise ValueError('Dataset content changed after construction')
                current = json_digest(digests)
            if current != dataset.source_digest:
                raise ValueError('Dataset content changed after construction')
            data.append({'source_sha256': current, 'cohort': dataset.cohort_identity, 'samples': len(dataset)})
        semantic = {k: v for k, v in cfg.items()
                    if k not in _OPERATIONAL and (k not in _LEGACY_DEFAULTS or v != _LEGACY_DEFAULTS[k])}
        self.identity = {'schema': 2, 'config': semantic, 'datasets': data, 'world_size': world_size,
                         'best_artifact_required': self.best_dir is not None,
                         'training_stage': training_stage,
                         'base_state': state_digest(self.model),
                         'tokenizer_state': state_digest(tokenizer) if tokenizer is not None else None,
                         'model_architecture': architecture_identity(self.model),
                         'tokenizer_architecture': architecture_identity(tokenizer),
                         'adapter_lineage': getattr(self.model, '_adapter_lineage', None),
                         'steps_per_epoch': steps_per_epoch, 'total_steps': scheduler.total_steps,
                         'runtime': {'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                                     'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
                                     'deterministic': torch.are_deterministic_algorithms_enabled(),
                                     'visible_cuda_devices': torch.cuda.device_count() if device.type == 'cuda' else 0,
                                     'cudnn_deterministic': torch.backends.cudnn.deterministic,
                                     'tf32': torch.backends.cuda.matmul.allow_tf32}}
        # Keep legacy NumPy-1 resume identities byte-for-byte unchanged. Python
        # 3.13 uses the new NumPy-2 preprocessing stack, whose promotion rules can
        # differ, so its runs must bind that stack rather than resume across it.
        if int(np.__version__.split('.')[0]) >= 2:
            self.identity['runtime']['numpy'] = np.__version__
            self.identity['runtime']['pandas'] = pd.__version__
        # JSON normalization also rejects unsupported config values and NaN.
        self.identity = json.loads(json.dumps(self.identity, sort_keys=True, allow_nan=False))
        self.identity_hash = json_digest(self.identity)
        self.epoch, self.batch, self.step, self.best = 0, 0, 0, float('inf')
        self.metrics = {}
        resume = cfg.get('resume_from')
        if resume:
            error, pending, commitment, artifacts = None, None, None, None
            try:
                pending, commitment, artifacts = self._read_checkpoint(Path(resume))
                if self.stop and pending['cursor']['step'] >= self.stop:
                    raise ValueError('stop_after_step must exceed the resumed cursor, or be zero to continue')
            except Exception as exc:
                error = exc
            self._collective_error(error)
            if dist.is_initialized():
                digest = torch.tensor(list(bytes.fromhex(commitment)), dtype=torch.uint8, device=device)
                gathered = [torch.empty_like(digest) for _ in range(world_size)]
                dist.all_gather(gathered, digest)
                if any(not torch.equal(digest, other) for other in gathered):
                    raise ValueError('Distributed checkpoint/cursor agreement mismatch; no state was applied')
            error = None
            try:
                self._apply_checkpoint(pending)
                if self.rank == 0 and artifacts:
                    self._restore_best(artifacts)
                elif self.rank == 0 and self.best_dir is not None and self.best_dir.exists():
                    # An export written after this checkpoint belongs to a later, now discarded step.
                    shutil.rmtree(self.best_dir)
            except Exception as exc:
                error = exc
            self._collective_error(error)

    def _collective_error(self, error):
        if dist.is_initialized():
            accepted = torch.tensor(int(error is None), device=next(self.model.parameters()).device)
            dist.all_reduce(accepted, op=dist.ReduceOp.MIN)
            if not accepted.item() and error is None:
                error = ValueError('Another rank rejected the checkpoint; no rank may train')
        if error is not None:
            raise error

    def _read_checkpoint(self, directory):
        directory, manifest = read_checkpoint_manifest(directory)
        if manifest['identity_sha256'] != self.identity_hash or manifest['identity'] != self.identity:
            raise ValueError('Resume dataset/cohort/config/base/world-size identity mismatch')
        if len(manifest['ranks']) != self.world_size:
            raise ValueError('Incomplete distributed checkpoint')
        path = directory / f'rank-{self.rank}.pt'
        # Hash and deserialize the same immutable bytes, avoiding a path TOCTOU.
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest['ranks'][self.rank]:
            raise ValueError('Checkpoint integrity mismatch')
        state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        if state['identity_sha256'] != self.identity_hash or state['rank'] != self.rank:
            raise ValueError('Checkpoint identity/rank mismatch')
        cursor = state['cursor']
        if any(type(cursor[k]) is not int or cursor[k] < 0 for k in ('epoch', 'batch', 'step')):
            raise ValueError('Invalid optimizer-boundary cursor')
        if (cursor['batch'] > self.steps_per_epoch
                or cursor['step'] != cursor['epoch'] * self.steps_per_epoch + cursor['batch']
                or cursor['step'] > self.scheduler.total_steps
                or state['scheduler']['last_epoch'] != cursor['step']
                or state['scheduler']['total_steps'] != self.scheduler.total_steps):
            raise ValueError('Checkpoint cursor/scheduler mismatch')
        artifacts = {}
        inventory = manifest['best_artifacts']
        if self.best_dir is not None and state['best'] is not None and not inventory:
            raise ValueError('Checkpoint is missing selected best inference artifacts')
        for name, digest in inventory.items():
            if not name or Path(name).name != name or name in ('.', '..'):
                raise ValueError('Invalid best artifact name')
            path = directory / 'best' / name
            if self.rank == 0:
                content = path.read_bytes()
                actual = hashlib.sha256(content).hexdigest()
                artifacts[name] = content
            else:
                actual = file_digest(path)
            if actual != digest:
                raise ValueError('Best inference artifact integrity mismatch')
        commitment = json_digest({'manifest': manifest, 'cursor': cursor})
        return state, commitment, artifacts

    def _apply_checkpoint(self, state):
        cursor = state['cursor']
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.epoch, self.batch, self.step = (cursor[k] for k in ('epoch', 'batch', 'step'))
        self.best = float('inf') if state['best'] is None else state['best']
        self.metrics = state['metrics']
        restore_rng(state['rng'])

    def _restore_best(self, artifacts):
        if self.best_dir is None:
            raise ValueError('Checkpoint contains best artifacts but no export destination')
        self.best_dir.mkdir(parents=True, exist_ok=True)
        if any(path.name not in artifacts or not path.is_file() or path.is_symlink()
               for path in self.best_dir.iterdir()):
            raise ValueError('Best inference destination contains unexpected artifacts')
        for name, content in artifacts.items():
            path = self.best_dir / name
            temporary = path.with_suffix(path.suffix + '.tmp')
            temporary.write_bytes(content)
            os.replace(temporary, path)

    def _snapshot_best(self, directory):
        if self.best_dir is None or not math.isfinite(self.best):
            return {}
        files = sorted(self.best_dir.iterdir())
        if not files or any(not path.is_file() or path.is_symlink() for path in files):
            raise ValueError('Selected best inference artifact is missing or unsafe')
        destination = directory / 'best'
        destination.mkdir(exist_ok=True)
        inventory = {}
        for path in files:
            content = path.read_bytes()
            with (destination / path.name).open('wb') as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            inventory[path.name] = hashlib.sha256(content).hexdigest()
        self._sync_directory(destination)
        return inventory

    def batches(self, loader, epoch):
        start = self.batch if epoch == self.epoch else 0
        if start > len(loader):
            raise ValueError('Resume batch cursor exceeds epoch')
        # Loader generators are private. Dataset access is deterministic and uses
        # shared epoch state; replaying skipped fetches consumes no model RNG.
        for index, batch in enumerate(loader):
            if index >= start:
                yield index, batch

    def boundary(self, epoch, next_batch, step, best, metrics=None, *, epoch_end=False):
        self.epoch, self.batch, self.step, self.best = epoch, next_batch, step, best
        self.metrics = metrics or {}
        stopped = bool((self.stop and step >= self.stop)
                       or (self.stop_requested is not None and self.stop_requested()))
        saved = bool(epoch_end or stopped or (self.interval and step % self.interval == 0))
        if saved:
            self.save()
        if self.progress_callback is not None:
            self.progress_callback({
                'epoch': epoch, 'batch': next_batch, 'optimizer_step': step,
                'total_steps': self.scheduler.total_steps, 'steps_per_epoch': self.steps_per_epoch,
                'best_validation_loss': best if math.isfinite(best) else None,
                'metrics': dict(self.metrics), 'checkpoint_saved': saved, 'epoch_end': epoch_end,
            })
        return stopped

    def save(self):
        directory = self.root / f'step-{self.step:012d}-epoch-{self.epoch:06d}-batch-{self.batch:08d}'
        directory.mkdir(parents=True, exist_ok=True)
        state = {'identity_sha256': self.identity_hash, 'rank': self.rank,
                 'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                 'scheduler': self.scheduler.state_dict(), 'rng': rng_state(),
                 'cursor': {'epoch': self.epoch, 'batch': self.batch, 'step': self.step},
                 'best': self.best if math.isfinite(self.best) else None, 'metrics': self.metrics}
        path = directory / f'rank-{self.rank}.pt'
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if dist.is_initialized():
            dist.barrier()
        error = None
        if self.rank == 0:
            try:
                manifest = {'identity': self.identity, 'identity_sha256': self.identity_hash,
                            'best_artifacts': self._snapshot_best(directory),
                            'ranks': [file_digest(directory / f'rank-{r}.pt') for r in range(self.world_size)]}
                self._json(directory / 'manifest.json', manifest)
                self._json(self.root / 'latest.json', {'checkpoint': directory.name})
            except Exception as exc:
                error = exc
        self._collective_error(error)

    @staticmethod
    def _json(path, value):
        temporary = path.with_suffix('.tmp')
        with temporary.open('w') as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        ExactResume._sync_directory(path.parent)

    @staticmethod
    def _sync_directory(path):
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def add_recovery_arguments(parser):
    parser.add_argument('--resume-from', help='Resume directory containing latest.json, or one committed checkpoint directory')
    parser.add_argument('--checkpoint-interval', type=int, default=None, help='Save every N optimizer steps; 0 saves epoch ends only')
    parser.add_argument('--stop-after-step', type=int, default=None, help='Save and stop at absolute optimizer step N; 0 disables')


def apply_recovery_arguments(config, args):
    values = config if isinstance(config, dict) else vars(config)
    for name in ('resume_from', 'checkpoint_interval', 'stop_after_step'):
        value = getattr(args, name)
        if value is not None:
            values[name] = value
    return config


def qlib_cli_config(defaults):
    import argparse
    parser = argparse.ArgumentParser(description='CUDA Qlib training with exact optimizer-boundary resume')
    parser.add_argument('--config', help='JSON object overriding Config defaults')
    add_recovery_arguments(parser)
    args = parser.parse_args()
    config = dict(vars(defaults))
    if args.config:
        overrides = json.loads(Path(args.config).read_text())
        if not isinstance(overrides, dict):
            raise ValueError('Training config must be a JSON object')
        config.update(overrides)
        # Config derived these two from save_path and the folder names before this file was read: derive
        # them again from what the file changed, unless the file names the path itself.
        for derived, folder in (('finetuned_tokenizer_path', 'tokenizer_save_folder_name'),
                                ('finetuned_predictor_path', 'predictor_save_folder_name')):
            if derived not in overrides and overrides.keys() & {'save_path', folder}:
                config[derived] = f"{config['save_path']}/{config[folder]}/checkpoints/best_model"
    return apply_recovery_arguments(config, args)
