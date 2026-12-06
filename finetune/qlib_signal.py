import numpy as np


def denormalize_feature(values, mean, std):
    """Convert normalized feature values back to raw scale."""
    return values * (std + 1e-5) + mean


def compute_raw_return_signals(preds, x, x_mean, x_std, close_index=3, last_close=None):
    """Build Qlib ranking signals from denormalized close-price returns.

    Args:
        preds: Normalized prediction paths shaped [batch, samples, pred_len, features].
        x: Normalized context array with shape [batch, context_len, features].
        x_mean: Per-sample normalization means with shape [batch, features].
        x_std: Per-sample normalization standard deviations with shape [batch, features].
        close_index: Feature index for close price.
        last_close: Optional raw last close values with shape [batch]. Pass this
            when the normalized context may have been clipped.

    Returns:
        Dictionary of raw-return signal arrays. Each value has shape [batch].
    """
    preds = np.asarray(preds, dtype=np.float32)
    if preds.ndim != 4 or min(preds.shape[:3]) < 1:
        raise ValueError("preds must have nonempty [batch, samples, horizon, features] dimensions")
    x = np.asarray(x, dtype=np.float32)
    x_mean = np.asarray(x_mean, dtype=np.float32)
    x_std = np.asarray(x_std, dtype=np.float32)

    close_mean = x_mean[:, close_index]
    close_std = x_std[:, close_index]
    if last_close is None:
        last_close = denormalize_feature(x[:, -1, close_index], close_mean, close_std)
    else:
        last_close = np.asarray(last_close, dtype=np.float32)
    pred_close = denormalize_feature(
        preds[:, :, :, close_index],
        close_mean[:, None, None],
        close_std[:, None, None],
    )

    safe_last_close = np.where(np.abs(last_close) > 1e-12, last_close, np.nan)
    return {
        'last': np.mean(pred_close[:, :, -1] / safe_last_close[:, None] - 1.0, axis=1),
        'mean': np.mean(np.mean(pred_close, axis=2) / safe_last_close[:, None] - 1.0, axis=1),
        'max': np.mean(np.max(pred_close, axis=2) / safe_last_close[:, None] - 1.0, axis=1),
        'min': np.mean(np.min(pred_close, axis=2) / safe_last_close[:, None] - 1.0, axis=1),
    }
