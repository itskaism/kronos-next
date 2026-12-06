import random
import numpy as np
import torch
from torch.utils.data import Dataset
from types import SimpleNamespace
from finetune.utils.exact_resume import file_digest, json_digest
from finetune.qlib_frames import frames_path, load_frames
try:
    from config import Config
except ImportError:
    from .config import Config


class QlibDataset(Dataset):
    """
    A PyTorch Dataset for handling Qlib financial time series data.

    Windows are indexed deterministically across workers and distributed ranks.
    Validation may retain training context, but never owns its loss targets.

    Args:
        data_type (str): The type of dataset to load, either 'train' or 'val'.

    Raises:
        ValueError: If `data_type` is not 'train' or 'val'.
    """

    def __init__(self, data_type: str = 'train', config=None):
        self.config = Config() if config is None else (SimpleNamespace(**config) if isinstance(config, dict) else config)
        if data_type not in ['train', 'val']:
            raise ValueError("data_type must be 'train' or 'val'")
        self.data_type = data_type

        self.current_epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()

        # Set paths and number of samples based on the data type.
        if data_type == 'train':
            self.data_path = str(frames_path(self.config.dataset_path, 'train_data'))
            self.n_samples = self.config.n_train_iter
        else:
            self.data_path = str(frames_path(self.config.dataset_path, 'val_data'))
            self.n_samples = self.config.n_val_iter

        self.source_digest = file_digest(self.data_path)
        self.data = load_frames(self.data_path)

        self.window = self.config.lookback_window + self.config.predict_window + 1

        self.symbols = sorted(self.data.keys())
        self.feature_list = self.config.feature_list
        self.time_feature_list = self.config.time_feature_list

        # Pre-compute all possible (symbol, start_index) pairs.
        self.indices = []
        self.loss_excludes = {}
        print(f"[{data_type.upper()}] Pre-computing sample indices...")
        for symbol in self.symbols:
            df = self.data[symbol].reset_index()
            series_len = len(df)
            num_samples = series_len - self.window + 1

            if num_samples > 0:
                # Generate time features and store them directly in the dataframe.
                df['minute'] = df['datetime'].dt.minute
                df['hour'] = df['datetime'].dt.hour
                df['weekday'] = df['datetime'].dt.weekday
                df['day'] = df['datetime'].dt.day
                df['month'] = df['datetime'].dt.month
                # Preserve target ownership separately from model attention.
                excluded = np.zeros(series_len, dtype=bool)
                if data_type == 'val':
                    excluded = (df['datetime'] <= self.config.train_time_range[1]).to_numpy()
                self.loss_excludes[symbol] = excluded
                self.data[symbol] = df[self.feature_list + self.time_feature_list]
                for i in range(num_samples):
                    if data_type == 'train' or not excluded[i + self.window - 1]:
                        self.indices.append((symbol, i))

        # The effective dataset size is the minimum of the configured iterations
        # and the total number of available samples.
        available_samples = len(self.indices)
        self.n_samples = min(self.n_samples, available_samples)
        if data_type == 'val':
            if self.n_samples <= 0:
                raise ValueError("Validation dataset has no owned targets after the training cutoff")
            # Select across the canonical full pool, not its first symbols.
            if self.n_samples < len(self.indices):
                positions = random.Random(self.config.seed).sample(range(len(self.indices)), self.n_samples)
                self.indices = [self.indices[position] for position in sorted(positions)]
        self.cohort_identity = json_digest({'kind': data_type, 'indices': self.indices,
                                            'window': self.window, 'samples': self.n_samples})
        self.set_epoch_seed(0)
        print(f"[{data_type.upper()}] Found {available_samples} possible samples. Using {self.n_samples} per epoch.")

    def set_epoch_seed(self, epoch: int):
        """
        Selects a reproducible, without-replacement training subset from the full pool.
        All ranks must use the same epoch to preserve disjoint index ownership.

        Args:
            epoch (int): The current epoch number.
        """
        self._shared_epoch.fill_(epoch)
        self._refresh_epoch(epoch)

    def _refresh_epoch(self, epoch):
        self.current_epoch = epoch
        # Uncapped datasets already expose the full pool to DistributedSampler.
        self.epoch_indices = None
        if self.data_type == 'train' and self.n_samples < len(self.indices):
            self.epoch_indices = random.Random(self.config.seed + epoch).sample(
                range(len(self.indices)), self.n_samples,
            )

    def __len__(self) -> int:
        """Returns the number of samples per epoch."""
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        epoch = int(self._shared_epoch.item())
        if epoch != self.current_epoch:
            self._refresh_epoch(epoch)
        # Distributed validation padding is forwarded, but does not own loss.
        padding = False
        if isinstance(idx, tuple):
            idx, padding = idx
        if not 0 <= idx < self.n_samples:
            raise IndexError(idx)
        sample_idx = idx
        if self.data_type == 'train' and self.epoch_indices is not None:
            sample_idx = self.epoch_indices[idx]
        symbol, start_idx = self.indices[sample_idx]

        # Extract the sliding window from the dataframe.
        df = self.data[symbol]
        end_idx = start_idx + self.window
        win_df = df.iloc[start_idx:end_idx]

        # Separate main features and time features.
        x = win_df[self.feature_list].values.astype(np.float32)
        x_stamp = win_df[self.time_feature_list].values.astype(np.float32)

        # Normalize the window. Mean and std are calculated strictly on the
        # lookback window (past data) to prevent future data leakage.
        past_len = self.config.lookback_window
        past_x = x[:past_len]

        x_mean = np.mean(past_x, axis=0)
        x_std  = np.std(past_x, axis=0)

        # Apply normalization and robust clipping to the entire sequence
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.config.clip, self.config.clip)

        # Convert to PyTorch tensors.
        x_tensor = torch.from_numpy(x)
        x_stamp_tensor = torch.from_numpy(x_stamp)

        loss_exclude = self.loss_excludes[symbol][start_idx:end_idx].copy()
        if padding:
            loss_exclude[:] = True
        return x_tensor, x_stamp_tensor, torch.from_numpy(loss_exclude)


if __name__ == '__main__':
    # Example usage and verification.
    print("Creating training dataset instance...")
    train_dataset = QlibDataset(data_type='train')

    print(f"Dataset length: {len(train_dataset)}")

    if len(train_dataset) > 0:
        try_x, try_x_stamp, loss_exclude = train_dataset[0]
        print(f"Sample feature shape: {try_x.shape}")
        print(f"Sample time feature shape: {try_x_stamp.shape}")
        print(f"Excluded loss targets: {loss_exclude.sum().item()}")
    else:
        print("Dataset is empty.")
