"""Data, evaluation, checkpoint and research helpers for Kronos."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "build_evaluation_cohort",
    "calibrated_intervals",
    "check_market_quality",
    "compute_ensemble_metrics",
    "evaluate_cohort_origin",
    "fit_train_calibration",
    "recover_evaluation_checkpoint",
    "save_evaluation_checkpoint",
]

_LAZY_EXPORTS: dict[str, str] = {
    "build_evaluation_cohort": ".evaluation_cohort",
    "calibrated_intervals": ".evaluation",
    "check_market_quality": ".data_audit",
    "compute_ensemble_metrics": ".evaluation",
    "evaluate_cohort_origin": ".evaluation_cohort",
    "fit_train_calibration": ".evaluation",
    "recover_evaluation_checkpoint": ".evaluation_cohort",
    "save_evaluation_checkpoint": ".evaluation_cohort",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
