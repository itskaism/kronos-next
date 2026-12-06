"""Opt-in immutable forecast receipt persistence for the local Web UI."""
import os
from pathlib import Path

from kronos_ops.forecast_receipt import ForecastReceiptStore


def _default_results_dir():
    return Path(__file__).resolve().parent / 'prediction_results' / 'receipts'


def receipt_store(results_dir=None, max_files=None):
    root = results_dir if results_dir is not None else os.getenv('KRONOS_FORECAST_RECEIPTS_DIR')
    if root is None:
        root = _default_results_dir()
    cap = int(os.getenv('KRONOS_PREDICTION_RESULTS_MAX_FILES', '100')) if max_files is None else max_files
    return ForecastReceiptStore(root, max_files=cap)


def save_prediction_results(receipt, *, results_dir=None, max_files=None):
    """Persist full canonical paths; propagate all validation/write/cap failures."""
    return receipt_store(results_dir, max_files).save(receipt)
