"""Shared validation for completed price bars."""
import numpy as np
import pandas as pd

def validate_prices(close: pd.Series) -> pd.Series:
    if not isinstance(close, pd.Series) or not isinstance(close.index, pd.DatetimeIndex):
        raise ValueError("A representation must be a price Series with a DatetimeIndex.")
    if close.empty or close.index.hasnans:
        raise ValueError("Price representation is empty or has missing timestamps.")
    if close.index.tz is None:
        raise ValueError("Use timezone-aware price timestamps.")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("Representation timestamps must be chronological and unique.")
    p = pd.to_numeric(close, errors="raise").to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Price closes must be finite and positive.")
    return pd.Series(p, index=close.index.tz_convert("UTC"), name=close.name)
