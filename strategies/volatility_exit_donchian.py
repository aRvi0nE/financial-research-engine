"""Donchian with an independent volatility-triggered exit, no entry gate."""
from dataclasses import replace
import hashlib

import numpy as np
import pandas as pd

from strategies.definitions import donchian_spec
from strategies.volatility_donchian import VOLATILITY_CANDLE

EXIT_THRESHOLD = 1.0
_NAT = np.iinfo(np.int64).min


def _exit_times(gate):
    """Downward crossings on consecutive, completed volatility bars."""
    if not isinstance(gate, pd.Series) or not isinstance(gate.index, pd.DatetimeIndex):
        raise ValueError("Need a timestamped volatility series.")
    if not gate.index.is_monotonic_increasing or gate.index.has_duplicates or gate.index.hasnans:
        raise ValueError("Volatility timestamps must be chronological and unique.")
    times = gate.index.as_unit("ns").asi8
    values = gate.to_numpy(dtype=float)
    consecutive = np.diff(times) == pd.Timedelta(VOLATILITY_CANDLE).value
    crossing = (consecutive & np.isfinite(values[:-1]) & np.isfinite(values[1:])
                & (values[:-1] > EXIT_THRESHOLD) & (values[1:] <= EXIT_THRESHOLD))
    return times[1:][crossing]


def _raw_breakouts(close, lookback):
    """Original close-only Donchian breakout conditions, not persistent state."""
    duration = pd.Timedelta(lookback)
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError("Need a positive elapsed-time lookback.")
    window = close.rolling(duration, closed="left", min_periods=1)
    ready = close.index >= close.index[0] + duration
    price = close.to_numpy(dtype=float)
    up = ready & (price > window.max().to_numpy())
    down = ready & (price < window.min().to_numpy())
    indices = np.flatnonzero(up | down)
    return close.index.as_unit("ns").asi8[indices], np.where(up[indices], 1., -1.)


def _forecasts_at(close, parameters, times, side, exits):
    """Latest actual breakout activates a direction; later exit neutralizes it.

    A simultaneous breakout and downward volatility crossing is neutral.
    Subsequent fresh breakouts can activate either direction regardless of
    volatility. Missing volatility neither creates nor implies a crossing.
    Query alignment matches the engine: right includes same-time events;
    left uses strictly earlier events for execution.
    """
    if side not in ("left", "right"):
        raise ValueError("Invalid as-of alignment.")
    query = pd.DatetimeIndex(times).as_unit("ns").asi8
    result = np.full((len(query), len(parameters)), np.nan, dtype=float)
    if not len(close) or not len(query):
        return result

    # Ignore all auxiliary events outside the available sampled history.
    # This still permits exits between completed Donchian bars: during
    # evaluation, queries can be later than the most recent sampled bar.
    # No event after its individual query time is ever used.
    exits = exits[exits >= close.index[0].value]
    at_exit = np.searchsorted(exits, query, side=side) - 1
    last_exit = np.full(len(query), _NAT, dtype=np.int64)
    known_exit = at_exit >= 0
    last_exit[known_exit] = exits[at_exit[known_exit]]

    for col, lookback in enumerate(parameters):
        breakout_times, direction = _raw_breakouts(close, lookback)
        at = np.searchsorted(breakout_times, query, side=side) - 1
        known = at >= 0
        # Preserve the original NaN warm-up before the first raw breakout.
        # An exit is a zero forecast, not an opposite directional forecast.
        active = breakout_times[at[known]] > last_exit[known]
        result[known, col] = np.where(active, direction[at[known]], 0.)
    return result


def volatility_exit_donchian_spec(kind, gate, base=None):
    """Use the existing clock-aware strategy interface; no engine changes."""
    if kind not in ("hawkes", "ewma"):
        raise ValueError("Unsupported volatility indicator.")
    base = donchian_spec() if base is None else base
    exits = _exit_times(gate)
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(gate, index=True).to_numpy().tobytes()
    ).hexdigest()

    def forecast_at(close, parameters, times, side):
        return _forecasts_at(close, parameters, times, side, exits)

    def forecast(close, lookback):
        return pd.Series(
            forecast_at(close, (lookback,), close.index, "right")[:, 0],
            index=close.index, name="signal",
        )

    return replace(
        base, name=f"donchian_{kind}_early_exit", forecast=forecast,
        forecast_at=forecast_at, reference_forecast=None,
        version=f"{base.version}-vol-exit-v1-{kind}-{digest}",
    )
