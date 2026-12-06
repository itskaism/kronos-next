"""Deterministic invented OHLCV bars; not market observations or training data.

The integer-period sawtooth, trend, spreads and volume below are authored test
inputs. There is no instrument, exchange, vendor, licence-bearing source CSV,
random seed, fitted parameter or model-generated expected output.
"""

import numpy as np
import pandas as pd


FEATURE_NAMES = ["open", "high", "low", "close", "volume", "amount"]


def synthetic_bars(length=600):
    index = np.arange(length, dtype=np.int64)
    opening = 2000.0 + index * 0.125 + (index % 17 - 8) * 0.25
    closing = opening + (index % 7 - 3) * 0.125
    high = np.maximum(opening, closing) + 0.5 + (index % 3) * 0.125
    low = np.minimum(opening, closing) - 0.5 - (index % 5) * 0.125
    volume = 100.0 + (index * 13 % 97)
    return pd.DataFrame({
        "timestamps": pd.date_range("2024-01-01", periods=length, freq="h", tz="UTC"),
        "open": opening,
        "high": high,
        "low": low,
        "close": closing,
        "volume": volume,
        "amount": volume * (opening + high + low + closing) / 4,
    })
