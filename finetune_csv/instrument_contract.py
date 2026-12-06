"""Explicit multi-asset CSV declarations; this does not verify a source's claims."""
from __future__ import annotations

from kronos_ops.asset_metadata import AssetClass, InstrumentSpec, validate_instrument_metadata


MARKETS = {
    AssetClass.FOREX: {"otc_spot", "cfd"},
    AssetClass.CRYPTO: {"spot", "perpetual"},
    AssetClass.FUTURES: {"futures"},
    AssetClass.EQUITY: {"cash"},
    AssetClass.ETF: {"cash"},
}


def declared_instrument(contract):
    """Return a validated version-2 instrument, or None for the legacy XAU contract.

    Metadata records calendar, roll and adjustment decisions. It does not fetch
    artifacts, apply corporate actions, roll contracts, or repair a dataset.
    """
    version = contract.get("schema_version", 1)
    if isinstance(version, bool) or version not in (1, 2):
        raise ValueError("data.contract.schema_version must be 1 or 2")
    if version == 1:
        if "instrument_spec" in contract:
            raise ValueError("instrument_spec requires data.contract.schema_version: 2")
        return None
    payload = contract.get("instrument_spec")
    if not isinstance(payload, dict) or set(payload) != {"instrument_id", "asset_class", "calendar_id", "metadata"}:
        raise ValueError("version 2 requires instrument_spec with instrument_id, asset_class, calendar_id and metadata")
    for key in ("instrument_id", "asset_class", "calendar_id"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"instrument_spec.{key} must be a nonempty string")
    if not isinstance(payload["metadata"], dict):
        raise ValueError("instrument_spec.metadata must be a mapping")
    spec = InstrumentSpec.from_dict(payload)
    validate_instrument_metadata(spec)
    if spec.instrument_id != contract["instrument"]:
        raise ValueError("instrument_spec.instrument_id must match data.contract.instrument")
    if spec.asset_class not in MARKETS or contract["market_type"] not in MARKETS[spec.asset_class]:
        raise ValueError("market_type is unsupported for the declared asset_class")
    if contract.get("price_domain") != "strictly_positive":
        raise ValueError("version 2 requires price_domain: strictly_positive; signed-price instruments are not supported")
    # The reusable InstrumentSpec validator checks presence; CSV contracts also
    # require declared semantic text instead of accepting accidental numeric IDs.
    for key, value in spec.metadata.items():
        if key in {"tick_size", "multiplier"}:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"instrument_spec.metadata.{key} must be a nonempty string")
    if spec.asset_class in (AssetClass.EQUITY, AssetClass.ETF):
        if spec.metadata.get("price_adjustment") not in {"raw", "split_adjusted", "total_return_adjusted"}:
            raise ValueError("equity/ETF metadata must declare price_adjustment")
    if spec.asset_class is AssetClass.FUTURES:
        if bool(spec.metadata.get("contract_id")) == bool(spec.metadata.get("continuous_series_method")):
            raise ValueError("futures must declare exactly one contract_id or continuous_series_method")
    if spec.asset_class is AssetClass.CRYPTO and contract["market_type"] == "perpetual":
        if not spec.metadata.get("settlement_currency") or spec.metadata.get("contract_type") not in {"linear", "inverse"}:
            raise ValueError("crypto perpetuals require settlement_currency and linear/inverse contract_type")
    return spec
