"""Asset class metadata and instrument specifications for the control plane.

This module is intentionally CPU-only and dependency-light. It records the
structured per-instrument context that data manifests, calendars, and
closeout reports need to make multi-market claims auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class AssetClass(str, Enum):
    """Supported top-level asset classes.

    The string values are the canonical identifiers used in manifests,
    registry rows, and ledger entries.
    """

    FOREX = "forex"
    CRYPTO = "crypto"
    FUTURES = "futures"
    EQUITY = "equity"
    ETF = "etf"
    FIXED_INCOME = "fixed_income"
    OTHER = "other"


_REQUIRED_METADATA: dict[AssetClass, tuple[str, ...]] = {
    AssetClass.FOREX: ("base_currency", "quote_currency", "pair"),
    AssetClass.CRYPTO: ("symbol", "venue", "quote_currency"),
    AssetClass.FUTURES: ("root_symbol", "tick_size", "multiplier", "roll_mask_uri", "roll_audit_uri"),
    AssetClass.EQUITY: ("ticker", "exchange", "currency", "corporate_actions_uri"),
    AssetClass.ETF: ("ticker", "exchange", "currency", "corporate_actions_uri"),
    AssetClass.FIXED_INCOME: ("instrument_code", "issuer", "currency"),
    AssetClass.OTHER: (),
}


def _coerce_asset_class(value: AssetClass | str) -> AssetClass:
    if isinstance(value, AssetClass):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("asset_class must be a non-empty string or AssetClass member")
    return AssetClass(value)


@dataclass(frozen=True)
class InstrumentSpec:
    """Structured description of a tradable instrument.

    `metadata` carries per-asset-class fields (currencies, ticker, roll
    artifact URIs, etc.). `validate_instrument_metadata` enforces the
    per-class required fields without mutating the spec.
    """

    instrument_id: str
    asset_class: AssetClass
    calendar_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.instrument_id, str) or not self.instrument_id.strip():
            raise ValueError("instrument_id must be a non-empty string")
        if not isinstance(self.calendar_id, str) or not self.calendar_id.strip():
            raise ValueError("calendar_id must be a non-empty string")
        coerced = _coerce_asset_class(self.asset_class)
        if coerced is not self.asset_class:
            object.__setattr__(self, "asset_class", coerced)
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})
        elif not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping if provided")
        else:
            object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "asset_class": self.asset_class.value,
            "calendar_id": self.calendar_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "InstrumentSpec":
        if not isinstance(payload, Mapping):
            raise ValueError("InstrumentSpec.from_dict expects a mapping")
        missing = [key for key in ("instrument_id", "asset_class", "calendar_id") if key not in payload]
        if missing:
            raise ValueError(f"InstrumentSpec payload missing required fields: {missing}")
        return cls(
            instrument_id=str(payload["instrument_id"]),
            asset_class=_coerce_asset_class(payload["asset_class"]),
            calendar_id=str(payload["calendar_id"]),
            metadata=dict(payload.get("metadata") or {}),
        )


def required_metadata_fields(asset_class: AssetClass | str) -> tuple[str, ...]:
    """Return the required metadata field names for an asset class."""
    return _REQUIRED_METADATA[_coerce_asset_class(asset_class)]


def validate_instrument_metadata(spec: InstrumentSpec) -> None:
    """Raise ValueError if the spec lacks required per-asset-class fields.

    Futures additionally require either `contract_id` or
    `continuous_series_method` to be present so the run cannot be
    ambiguous about which contract series the data represents.
    """
    if not isinstance(spec, InstrumentSpec):
        raise TypeError("validate_instrument_metadata expects an InstrumentSpec")

    asset_class = spec.asset_class
    metadata = spec.metadata
    missing: list[str] = []
    for field_name in _REQUIRED_METADATA[asset_class]:
        value = metadata.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field_name)

    if asset_class is AssetClass.FUTURES:
        contract_id = metadata.get("contract_id")
        method = metadata.get("continuous_series_method")
        contract_present = isinstance(contract_id, str) and contract_id.strip()
        method_present = isinstance(method, str) and method.strip()
        if not contract_present and not method_present:
            missing.append("contract_id|continuous_series_method")

    if missing:
        raise ValueError(
            f"InstrumentSpec for asset_class={asset_class.value} missing required metadata: {missing}"
        )

    if asset_class is AssetClass.FUTURES:
        invalid: list[str] = []
        for numeric_field in ("tick_size", "multiplier"):
            value = metadata.get(numeric_field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                invalid.append(numeric_field)
                continue
            if not math.isfinite(value) or value <= 0:
                invalid.append(numeric_field)
        if invalid:
            raise ValueError(
                f"InstrumentSpec for asset_class=futures has invalid numeric metadata "
                f"(must be finite positive number): {invalid}"
            )


__all__ = [
    "AssetClass",
    "InstrumentSpec",
    "required_metadata_fields",
    "validate_instrument_metadata",
]
