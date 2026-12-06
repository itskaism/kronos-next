"""Stable timeframe identities shared by curation, training and inference."""
from types import MappingProxyType


TIMEFRAME_NAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1")
TIMEFRAME_IDS = MappingProxyType({name: index for index, name in enumerate(TIMEFRAME_NAMES)})


def validate_timeframes(names):
    """Return an immutable selection without normalizing or renumbering identities."""
    if not isinstance(names, (list, tuple)):
        raise ValueError("timeframes must be a list or tuple of canonical names")
    result = tuple(names)
    if any(not isinstance(name, str) or name not in TIMEFRAME_IDS for name in result):
        raise ValueError(f"timeframes must contain only canonical names: {TIMEFRAME_NAMES}")
    if len(set(result)) != len(result):
        raise ValueError("timeframes must not contain duplicate names")
    return result


def timeframe_id(name):
    """Resolve one exact canonical name; never infer identity from timestamps."""
    if not isinstance(name, str) or name not in TIMEFRAME_IDS:
        raise ValueError(f"Unsupported timeframe: {name!r}")
    return TIMEFRAME_IDS[name]
