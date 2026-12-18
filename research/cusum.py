"""Step 2: one common, volatility-normalized CUSUM event clock.

Requires numpy and pandas >= 2.0. Use the original price data, not resampled
candidate bars. Timestamps must be UTC close/availability times. No strategy,
prediction target, transaction cost, or test data is involved.

Usage:
    from research import cusum
    events = cusum.generate_events(
        train,
        start=ranking.attrs["calibration_end"],
        end=ranking.attrs["evaluation_end"],
    )
    print(events.head())

Protocol:
    - Close-to-close log returns on the original observations.
    - Daily closing price = last observed close in a completed UTC day.
      Day intervals are (midnight, next midnight], consistent with the
      sampling module. Empty days are omitted, not forward-filled.
    - Estimate the standard deviation of consecutive nonempty daily log
      returns with pandas EWM, span=100, adjust=False, bias=False.
      Require 100 observed daily returns to initialize by default.
      For non-24/7 markets these are trading-day close-to-close returns,
      including gaps between sessions, rather than exact 24-hour returns.
    - For each original return, use only a volatility estimate available
      at or before the START of that return interval. It is constant
      through a UTC day if no new completed daily estimate is available.
    - Normalize the original log returns by this volatility; apply
      symmetric CUSUM with a constant dimensionless threshold (default 1).
      Reset only the accumulator that strictly crosses its barrier.
    - Process the clock continuously through valid warm-up observations.
      Optional start/end only restrict returned events to (start, end].
      Never reset the clock merely because output starts at a later date.
    - Volatility is never backfilled; undefined/zero-volatility intervals
      are excluded and reset both accumulators. Missing source prices are
      rejected; missing timestamps are not filled. Gaps are measured as
      observed close-to-close returns.
    - An event's direction describes the triggering past movement; it is
      NOT a forecast, return label or trading instruction.

The normalized-return version, 100-observation warm-up, and threshold are
fixed research choices. It is an event sampler, not a significance test.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _utc_timestamp(value, name: str) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    t = pd.to_datetime(value, utc=True, errors="raise")
    if not isinstance(t, pd.Timestamp) or pd.isna(t):
        raise ValueError(f"{name} must be a single valid timestamp.")
    return t


def _prepare_prices(
    data: pd.DataFrame | pd.Series,
    timestamp_col: str,
    price_col: str,
    timestamp_unit: Optional[str],
    training_end,
    end,
) -> pd.Series:
    if isinstance(data, pd.Series):
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("A price Series must have a DatetimeIndex.")
        prices = data
        raw_index = data.index
    elif isinstance(data, pd.DataFrame):
        if not data.columns.is_unique or price_col not in data:
            raise ValueError(f"Data must have unique columns and {price_col!r}.")
        prices = data[price_col]
        if timestamp_col in data:
            raw_index = data[timestamp_col]
        elif isinstance(data.index, pd.DatetimeIndex):
            raw_index = data.index
        else:
            raise ValueError(f"Provide {timestamp_col!r} or a DatetimeIndex.")
    else:
        raise TypeError("data must be a pandas DataFrame or price Series.")
    if pd.api.types.is_numeric_dtype(raw_index) and timestamp_unit is None:
        raise ValueError("Numeric timestamps require timestamp_unit='ms', 'us', etc.")
    if timestamp_unit is not None and not isinstance(raw_index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(pd.to_datetime(raw_index, utc=True, unit=timestamp_unit, errors="raise"))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(raw_index, utc=True, errors="raise"))
    if index.hasnans:
        raise ValueError("Missing timestamps.")
    # Exclude non-training/future rows before checking price values.
    keep = np.ones(len(index), dtype=bool)
    if training_end is not None:
        keep &= index < training_end
    if end is not None:
        keep &= index <= end
    index = index[keep]
    prices = prices.iloc[np.flatnonzero(keep)]
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Original timestamps must be chronological and unique.")
    if len(index) < 2:
        raise ValueError("At least two training price observations are required.")
    values = pd.to_numeric(prices, errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Closing prices must be finite and strictly positive.")
    return pd.Series(values, index=index, name="close")


def daily_volatility(close: pd.Series, span: int = 100) -> pd.Series:
    """Daily EWM log-return volatility indexed by its UTC availability time.

    The first valid estimate requires 'span' daily returns (span+1
    nonempty daily closes). All values are causal, not centered/forward
    looking. An estimate at midnight may normalize a return STARTING at
    that midnight, never the return that just ended there.
    """
    if isinstance(span, bool) or not isinstance(span, (int, np.integer)) or span < 2:
        raise ValueError("span must be an integer >= 2.")
    if not isinstance(close.index, pd.DatetimeIndex) or close.empty:
        raise ValueError("close must have a nonempty DatetimeIndex.")
    if close.index.tz is None or str(close.index.tz) != "UTC":
        raise ValueError("close must have a UTC DatetimeIndex.")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("close timestamps must be chronological and unique.")
    a = close.to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("close values must be positive and finite.")
    daily_close = close.resample("1D", label="right", closed="right").last().dropna()
    # Do not publish a daily closing price for an unfinished UTC day.
    daily_close = daily_close.loc[daily_close.index <= close.index[-1]]
    daily_returns = np.log(daily_close).diff()
    volatility = daily_returns.ewm(span=int(span), adjust=False, min_periods=int(span)).std(bias=False)
    return volatility.rename("daily_volatility")


def symmetric_cusum(normalized_returns: np.ndarray, threshold: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return observation indices and signed cumulative movements at crossings.

    Nonfinite returns reset both accumulators (never backfill or bridge
    undefined volatility). Use strict > / <, as in the book's CUSUM code.
    Only the accumulator which crosses its threshold is reset on an event.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite.")
    z = np.asarray(normalized_returns, dtype=np.float64)
    if z.ndim != 1:
        raise ValueError("normalized_returns must be one-dimensional.")
    indices = []
    movements = []
    s_pos = s_neg = 0.0
    for i, ret in enumerate(z):
        if not np.isfinite(ret):
            s_pos = s_neg = 0.0
            continue
        s_pos = max(0.0, s_pos + ret)
        s_neg = min(0.0, s_neg + ret)
        if s_neg < -threshold:
            indices.append(i)
            movements.append(s_neg)
            s_neg = 0.0
        elif s_pos > threshold:
            indices.append(i)
            movements.append(s_pos)
            s_pos = 0.0
    return np.asarray(indices, dtype=np.intp), np.asarray(movements, dtype=np.float64)


def generate_events(
    data: pd.DataFrame | pd.Series,
    *,
    timestamp_col: str = "timestamp",
    price_col: str = "close",
    timestamp_unit: Optional[str] = None,
    span: int = 100,
    threshold: float = 1.0,
    start=None,
    end=None,
    training_end=None,
) -> pd.DataFrame:
    """Generate the common CUSUM events from original price observations.

    Parameters:
        data: raw training price data (not volume/tick/dollar bars).
        start, end: exclusive lower / inclusive upper event bounds.
        training_end: optional exclusive cutoff when passing unsplit data.
        span: number of daily observations controlling EWM decay, also
            required for warm-up. Default 100; do not tune for performance.
        threshold: dimensionless CUSUM barrier, default one daily-vol unit.

    Returned columns:
        timestamp, close, daily_volatility, direction, cumulative_move.
        direction is +1/-1 for the triggering movement, not a target label.
        cumulative_move is expressed in normalized volatility units.

    If properly initialized but no crossings occur, return an empty frame.
    If no valid volatility estimate is available for any return, raise a
    clear error rather than presenting a misleading empty event dataset.
    """
    start = _utc_timestamp(start, "start")
    end = _utc_timestamp(end, "end")
    training_end = _utc_timestamp(training_end, "training_end")
    if start is not None and end is not None and end <= start:
        raise ValueError("end must be later than start.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite.")
    close = _prepare_prices(data, timestamp_col, price_col, timestamp_unit, training_end, end)
    vol = daily_volatility(close, span)
    raw = np.diff(np.log(close.to_numpy(dtype=np.float64)))
    # Look up the latest daily volatility KNOWN when the interval starts.
    # This avoids using the return ending at midnight in its own normalizer.
    vol_pos = vol.index.searchsorted(close.index[:-1], side="right") - 1
    scale = np.full(len(raw), np.nan)
    known = vol_pos >= 0
    if known.any():
        scale[known] = vol.to_numpy(dtype=np.float64)[vol_pos[known]]
    valid = np.isfinite(scale) & (scale > 0)
    if not valid.any():
        raise ValueError(
            f"No valid daily volatility; supply more than {span} completed nonempty daily returns and nonconstant prices."
        )
    normalized = np.full(len(raw), np.nan)
    np.divide(raw, scale, out=normalized, where=valid)
    # Rare numerical overflow is treated as invalid rather than backfilled.
    normalized[~np.isfinite(normalized)] = np.nan
    i, movement = symmetric_cusum(normalized, threshold)
    closing_rows = i + 1
    events = pd.DataFrame({
        "timestamp": close.index[closing_rows],
        "close": close.to_numpy()[closing_rows],
        "daily_volatility": scale[i],
        "direction": np.sign(movement).astype(np.int8),
        "cumulative_move": movement,
    })
    if start is not None:
        events = events.loc[events.timestamp > start]
    if end is not None:
        events = events.loc[events.timestamp <= end]
    events = events.reset_index(drop=True)
    valid_period = np.isfinite(normalized)
    first = (
        close.index[1:][np.flatnonzero(valid_period)[0]].isoformat()
        if valid_period.any() else None
    )
    events.attrs.update(
        span=int(span),
        threshold=float(threshold),
        first_valid_return=first,
        start=None if start is None else start.isoformat(),
        end=None if end is None else end.isoformat(),
        observed_returns=len(raw),
        eligible_returns=int(valid_period.sum()),
    )
    return events
