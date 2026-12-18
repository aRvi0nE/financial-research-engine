"""Close-only modified Donchian breakout. Parameters are elapsed-time durations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.prices import validate_prices

DEFAULT_LOOKBACKS = (
    "12h", "19h", "29h", "45h", "70h", "108h", "168h", "260h",
    "404h", "627h", "973h", "1510h", "2343h", "3637h", "5644h", "8760h",
)

# Original search plus both previously evaluated finer lookback regions.
# Keep the entire search together for the multiple-comparison adjustment.
LOOKBACKS = tuple(
    f"{h}h" for h in sorted(
        {int(pd.Timedelta(p) / pd.Timedelta(hours=1)) for p in DEFAULT_LOOKBACKS}
        | set(range(48, 265, 12))
        | set(range(150 * 24, 365 * 24 + 1, 5 * 24))
    )
)

def _donchian(close: pd.Series, lookback) -> pd.Series:
    """Internal calculation on validated prices."""
    if isinstance(lookback, (int, float, np.number)):
        raise ValueError("Specify the lookback duration with units, e.g. '42D'.")
    try:
        duration = pd.Timedelta(lookback)
    except (ValueError, TypeError) as exc:
        raise ValueError("Lookback must be a fixed duration, e.g. '42D'.") from exc
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError("Lookback must be a positive calendar duration.")
    # Exclude current close; include the precise left-hand boundary.
    window = close.rolling(duration, closed="left", min_periods=1)
    upper = window.max()
    lower = window.min()
    ready = close.index >= close.index[0] + duration
    p = close.to_numpy(dtype=np.float64)
    states = np.full(len(p), np.nan, dtype=np.float64)
    states[ready & (p > upper.to_numpy())] = 1.0
    states[ready & (p < lower.to_numpy())] = -1.0
    # Until a breakout occurs, remain unknown; never fill backwards.
    return pd.Series(states, index=close.index, name="signal").ffill()


def donchian_signal(close: pd.Series, lookback) -> pd.Series:
    """Causal modified close-only Donchian state for one elapsed-time lookback."""
    return _donchian(validate_prices(close), lookback)
