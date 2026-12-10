import os
import re
import yaml
from typing import Dict, Any
import torch
from finetune_csv.preprocessing import validate_data_contract
from kronos_ops.checkpoint_pairing import published_pair_problem
from finetune.utils.predictor_options import resolve_s1_conditioning, resolve_predictor_precision
from finetune.utils.adapters import resolve_adapter_filters


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "config_xauusd.yaml")


def training_device(config, local_rank=None):
    """Training requires CUDA; explicit CPU mode is not supported."""
    if not config.use_cuda:
        raise RuntimeError("Training requires CUDA; CPU training is forbidden")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable")
    index = config.device_id if local_rank is None else local_rank
    torch.cuda.set_device(index)
    return torch.device(f"cuda:{index}")


class ConfigLoader:
    
    def __init__(self, config_path: str):

        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"config file not found: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        config = self._expand_environment_values(config)
        config = self._resolve_dynamic_paths(config)
        
        return config

    def _expand_environment_values(self, value):
        """Expand environment variables and user home markers in config strings."""
        if isinstance(value, dict):
            return {key: self._expand_environment_values(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._expand_environment_values(item) for item in value]
        if isinstance(value, str):
            references = re.findall(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))", value)
            missing = sorted({braced or plain for braced, plain in references if (braced or plain) not in os.environ})
            if missing:
                raise ValueError(f"Unresolved environment variables: {', '.join(missing)}; set them or use explicit local paths")
            return os.path.expanduser(os.path.expandvars(value))
        return value
    
    def _resolve_dynamic_paths(self, config: Dict[str, Any]) -> Dict[str, Any]:

        model_paths = config.get('model_paths') or {}
        exp_name = model_paths.get('exp_name', '')
        if not exp_name:
            return config

        def resolve(key, automatic):
            if key not in model_paths:
                return
            current_value = model_paths[key]
            # An empty value asks for the automatic path; otherwise only the {exp_name} placeholder is filled in.
            if current_value == "" or current_value is None:
                model_paths[key] = automatic()
            elif isinstance(current_value, str) and '{exp_name}' in current_value:
                model_paths[key] = current_value.format(exp_name=exp_name)

        experiment_root = f"{model_paths.get('base_path', '')}/{exp_name}"
        resolve('base_save_path', lambda: experiment_root)
        # The automatic tokenizer checkpoint is where the tokenizer stage saves its best model
        # (CustomFinetuneConfig._compute_full_paths), also under a custom save directory or name.
        resolve('finetuned_tokenizer', lambda: os.path.join(
            model_paths.get('base_save_path') or experiment_root,
            model_paths.get('tokenizer_save_name', 'tokenizer'), 'best_model'))

        return config
    
    def get(self, key: str, default=None):
 
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_data_config(self) -> Dict[str, Any]:
        return self.config.get('data', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        return self.config.get('training', {})
    
    def get_model_paths(self) -> Dict[str, str]:
        return self.config.get('model_paths', {})
    
    def get_experiment_config(self) -> Dict[str, Any]:
        return self.config.get('experiment', {})
    
    def get_device_config(self) -> Dict[str, Any]:
        return self.config.get('device', {})
    
    def get_distributed_config(self) -> Dict[str, Any]:
        return self.config.get('distributed', {})
    
    def update_config(self, updates: Dict[str, Any]):

        def update_nested_dict(d, u):
            for k, v in u.items():
                if isinstance(v, dict):
                    d[k] = update_nested_dict(d.get(k, {}), v)
                else:
                    d[k] = v
            return d
        
        self.config = update_nested_dict(self.config, updates)
    
    def save_config(self, save_path: str = None):

        if save_path is None:
            save_path = self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True, indent=2)
    
    def print_config(self):
        print("=" * 50)
        print("Current configuration:")
        print("=" * 50)
        yaml.dump(self.config, default_flow_style=False, allow_unicode=True, indent=2)
        print("=" * 50)


class CustomFinetuneConfig:
    
    def __init__(self, config_path: str = None):

        if config_path is None:
            config_path = DEFAULT_CONFIG_PATH
        
        self.loader = ConfigLoader(config_path)
        self._load_all_configs()
    
    def _load_all_configs(self):

        data_config = self.loader.get_data_config()
        self.data_path = data_config.get('data_path')
        self.data_contract = data_config.get('contract')
        if 'sources' in data_config:
            from finetune_csv.pooled_dataset import validate_sources
            if self.data_path is not None or self.data_contract is not None:
                raise ValueError("Use data.sources or data_path/contract, not both")
            self.data_sources = validate_sources(data_config['sources'], policy=data_config.get('pool_sampling'))
        if 'pool_sampling' in data_config:
            from finetune_csv.pooled_dataset import validate_pool_sampling
            if not hasattr(self, 'data_sources'):
                raise ValueError("pool_sampling requires data.sources")
            self.pool_sampling = validate_pool_sampling(data_config['pool_sampling'], self.data_sources)
        self.lookback_window = data_config.get('lookback_window', 463)
        self.predict_window = data_config.get('predict_window', 48)
        self.max_context = data_config.get('max_context', 512)
        window = self.lookback_window + self.predict_window + 1
        if window > self.max_context:
            # Each training window holds lookback + predict + 1 rows; inference attends to at most max_context.
            raise ValueError(
                f"data.lookback_window + data.predict_window + 1 = {window} rows exceeds data.max_context = "
                f"{self.max_context}; reduce lookback_window to at most "
                f"{self.max_context - self.predict_window - 1} or shorten predict_window")
        self.clip = data_config.get('clip', 5.0)
        self.split_mode = data_config.get('split_mode', 'ratio')
        self.train_end_time = data_config.get('train_end_time')
        self.val_end_time = data_config.get('val_end_time')
        self.test_end_time = data_config.get('test_end_time')
        self.train_ratio = data_config.get('train_ratio', 0.9)
        self.val_ratio = data_config.get('val_ratio', 0.1)
        self.test_ratio = data_config.get('test_ratio', 0.0)
        
        # training configuration
        training_config = self.loader.get_training_config()
        # support training epochs of tokenizer and basemodel separately
        self.tokenizer_epochs = training_config.get('tokenizer_epochs', 30)
        self.basemodel_epochs = training_config.get('basemodel_epochs', 30)

        if 'epochs' in training_config and 'tokenizer_epochs' not in training_config:
            self.tokenizer_epochs = training_config.get('epochs', 30)
        if 'epochs' in training_config and 'basemodel_epochs' not in training_config:
            self.basemodel_epochs = training_config.get('epochs', 30)
        
        self.batch_size = training_config.get('batch_size', 160)
        self.log_interval = training_config.get('log_interval', 50)
        self.num_workers = training_config.get('num_workers', 6)
        self.seed = training_config.get('seed', 100)
        self.tokenizer_learning_rate = training_config.get('tokenizer_learning_rate', 2e-4)
        self.predictor_learning_rate = training_config.get('predictor_learning_rate', 4e-5)
        self.s1_conditioning = resolve_s1_conditioning(training_config)
        self.predictor_precision = resolve_predictor_precision(training_config)
        self.adam_beta1 = training_config.get('adam_beta1', 0.9)
        self.adam_beta2 = training_config.get('adam_beta2', 0.95)
        self.adam_weight_decay = training_config.get('adam_weight_decay', 0.1)
        self.accumulation_steps = training_config.get('accumulation_steps', 1)
        self.resume_from = training_config.get('resume_from')
        self.checkpoint_interval = training_config.get('checkpoint_interval', 0)
        self.stop_after_step = training_config.get('stop_after_step', 0)
        self.persistent_workers = training_config.get('persistent_workers', False)
        self.adapter_rank = training_config.get('adapter_rank', 0)
        self.adapter_alpha = training_config.get('adapter_alpha', 1.0)
        self.adapter_targets, self.adapter_layers = resolve_adapter_filters(training_config)
        
        model_paths = self.loader.get_model_paths()
        self.exp_name = model_paths.get('exp_name', 'default_experiment')
        self.pretrained_tokenizer_path = model_paths.get('pretrained_tokenizer')
        self.pretrained_predictor_path = model_paths.get('pretrained_predictor')
        pair_problem = published_pair_problem(self.pretrained_predictor_path, self.pretrained_tokenizer_path)
        if pair_problem:
            raise ValueError(pair_problem)
        self.base_save_path = model_paths.get('base_save_path')
        self.tokenizer_save_name = model_paths.get('tokenizer_save_name', 'tokenizer')
        self.basemodel_save_name = model_paths.get('basemodel_save_name', 'basemodel')
        self.finetuned_tokenizer_path = model_paths.get('finetuned_tokenizer')
        
        experiment_config = self.loader.get_experiment_config()
        self.experiment_name = experiment_config.get('name', 'kronos_custom_finetune')
        self.experiment_description = experiment_config.get('description', '')
        self.use_comet = experiment_config.get('use_comet', False)
        self.train_tokenizer = experiment_config.get('train_tokenizer', True)
        self.train_basemodel = experiment_config.get('train_basemodel', True)
        self.skip_existing = experiment_config.get('skip_existing', False)

        unified_pretrained = experiment_config.get('pre_trained', None)
        self.pre_trained_tokenizer = experiment_config.get('pre_trained_tokenizer', unified_pretrained if unified_pretrained is not None else True)
        self.pre_trained_predictor = experiment_config.get('pre_trained_predictor', unified_pretrained if unified_pretrained is not None else True)
        
        device_config = self.loader.get_device_config()
        self.use_cuda = device_config.get('use_cuda', True)
        self.device_id = device_config.get('device_id', 0)
        
        distributed_config = self.loader.get_distributed_config()
        self.use_ddp = distributed_config.get('use_ddp', False)
        self.ddp_backend = distributed_config.get('backend', 'nccl')
        
        self._compute_full_paths()
        if self.data_contract is not None or hasattr(self, 'data_sources'):
            self._validate_contract_inputs()

    def _validate_contract_inputs(self):
        sources = getattr(self, 'data_sources', [{'data_path': self.data_path, 'contract': self.data_contract}])
        for source in sources:
            contract, path = source['contract'], source['data_path']
            instrument = contract.get("instrument", "declared instrument") if isinstance(contract, dict) else "declared instrument"
            if not path or not os.path.isfile(path):
                hint = " (KRONOS_XAUUSD_CSV)" if instrument == "XAUUSD" else ""
                raise FileNotFoundError(f"Set data.data_path{hint} to an existing user-owned {instrument} CSV; no bundled market data is supplied")
            validate_data_contract(contract)
        if self.split_mode != 'time' or self.train_end_time is None or self.val_end_time is None:
            raise ValueError(f"{instrument} training requires split_mode: time and explicit train_end_time/val_end_time from the available data")
        for key, path in (("pretrained_tokenizer", self.pretrained_tokenizer_path),
                          ("pretrained_predictor", self.pretrained_predictor_path)):
            if not path or not os.path.isdir(path):
                raise FileNotFoundError(f"model_paths.{key} must be an existing local checkpoint directory; this config does not download models")
    
    def _compute_full_paths(self):

        self.tokenizer_save_path = os.path.join(self.base_save_path, self.tokenizer_save_name)
        self.tokenizer_best_model_path = os.path.join(self.tokenizer_save_path, 'best_model')
        
        self.basemodel_save_path = os.path.join(self.base_save_path, self.basemodel_save_name)
        self.basemodel_best_model_path = os.path.join(self.basemodel_save_path, 'best_model')
    
    def get_tokenizer_config(self):

        return {
            'data_path': self.data_path,
            **({'data_sources': self.data_sources} if hasattr(self, 'data_sources') else {}),
            **({'pool_sampling': self.pool_sampling} if hasattr(self, 'pool_sampling') else {}),
            'data_contract': self.data_contract,
            'lookback_window': self.lookback_window,
            'predict_window': self.predict_window,
            'max_context': self.max_context,
            'clip': self.clip,
            'split_mode': self.split_mode,
            'train_end_time': self.train_end_time,
            'val_end_time': self.val_end_time,
            'test_end_time': self.test_end_time,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'epochs': self.tokenizer_epochs,
            'batch_size': self.batch_size,
            'log_interval': self.log_interval,
            'num_workers': self.num_workers,
            'seed': self.seed,
            'learning_rate': self.tokenizer_learning_rate,
            'adam_beta1': self.adam_beta1,
            'adam_beta2': self.adam_beta2,
            'adam_weight_decay': self.adam_weight_decay,
            'accumulation_steps': self.accumulation_steps,
            'resume_from': self.resume_from,
            'checkpoint_interval': self.checkpoint_interval,
            'stop_after_step': self.stop_after_step,
            'persistent_workers': self.persistent_workers,
            'pretrained_model_path': self.pretrained_tokenizer_path,
            'save_path': self.tokenizer_save_path,
            'use_comet': self.use_comet
        }
    
    def get_basemodel_config(self):

        return {
            'data_path': self.data_path,
            **({'data_sources': self.data_sources} if hasattr(self, 'data_sources') else {}),
            **({'pool_sampling': self.pool_sampling} if hasattr(self, 'pool_sampling') else {}),
            'data_contract': self.data_contract,
            'lookback_window': self.lookback_window,
            'predict_window': self.predict_window,
            'max_context': self.max_context,
            'clip': self.clip,
            'split_mode': self.split_mode,
            'train_end_time': self.train_end_time,
            'val_end_time': self.val_end_time,
            'test_end_time': self.test_end_time,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'epochs': self.basemodel_epochs,
            'batch_size': self.batch_size,
            'log_interval': self.log_interval,
            'num_workers': self.num_workers,
            'seed': self.seed,
            'predictor_learning_rate': self.predictor_learning_rate,
            's1_conditioning': self.s1_conditioning,
            'predictor_precision': self.predictor_precision,
            'tokenizer_learning_rate': self.tokenizer_learning_rate,
            'adam_beta1': self.adam_beta1,
            'adam_beta2': self.adam_beta2,
            'adam_weight_decay': self.adam_weight_decay,
            'resume_from': self.resume_from,
            'checkpoint_interval': self.checkpoint_interval,
            'stop_after_step': self.stop_after_step,
            'persistent_workers': self.persistent_workers,
            'adapter_rank': self.adapter_rank,
            'adapter_alpha': self.adapter_alpha,
            'adapter_targets': self.adapter_targets,
            'adapter_layers': self.adapter_layers,
            'pretrained_tokenizer_path': self.finetuned_tokenizer_path,
            'pretrained_predictor_path': self.pretrained_predictor_path,
            'save_path': self.basemodel_save_path,
            'use_comet': self.use_comet
        }
    
    def print_config_summary(self):

        print("=" * 60)
        print("Kronos finetuning configuration summary")
        print("=" * 60)
        print(f"Experiment name: {self.exp_name}")
        print(f"Data path: {self.data_path}")
        print(f"Lookback window: {self.lookback_window}")
        print(f"Predict window: {self.predict_window}")
        print(f"Split mode: {self.split_mode}")
        if self.split_mode == 'time':
            print(f"Train end time: {self.train_end_time}")
            print(f"Validation end time: {self.val_end_time}")
            print(f"Test end time: {self.test_end_time}")
        else:
            print(f"Split ratios: train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio}")
        print(f"Tokenizer training epochs: {self.tokenizer_epochs}")
        print(f"Basemodel training epochs: {self.basemodel_epochs}")
        print(f"Batch size: {self.batch_size}")
        print(f"Tokenizer learning rate: {self.tokenizer_learning_rate}")
        print(f"Predictor learning rate: {self.predictor_learning_rate}")
        print(f"Train tokenizer: {self.train_tokenizer}")
        print(f"Train basemodel: {self.train_basemodel}")
        print(f"Skip existing: {self.skip_existing}")
        print(f"Use pre-trained tokenizer: {self.pre_trained_tokenizer}")
        print(f"Use pre-trained predictor: {self.pre_trained_predictor}")
        print(f"Base save path: {self.base_save_path}")
        print(f"Tokenizer save path: {self.tokenizer_save_path}")
        print(f"Basemodel save path: {self.basemodel_save_path}")
        print("=" * 60)
