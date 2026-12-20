"""Hawkes-inspired normalized-range predictor, not a directional strategy."""
import math
import numpy as np
import pandas as pd

FREQUENCIES = ("1min", "5min", "15min", "1h", "4h", "12h", "1d")
ATR_DAYS = (7, 14, 28, 56)
HALF_LIVES = ("15min", "1h", "4h", "12h", "1d", "3d", "7d")
MIN_ATR_COVERAGE = 0.95
WARMUP_HALF_LIVES = 5


def parameter_grid():
    return [(f, a, h) for f in FREQUENCIES for a in ATR_DAYS
            for h in HALF_LIVES if pd.Timedelta(h) >= pd.Timedelta(f)]


def time_bars(minute, frequency):
    """Aggregate real highs/lows/last close on completed UTC time bars.

    minute is on a regular 1-minute availability grid with NaN for missing
    candles. A bar is valid only if all of its source minutes are present.
    Retain missing bar slots rather than changing the decay clock.
    """
    step = pd.Timedelta(frequency)
    n = int(step / pd.Timedelta(minutes=1))
    if n == 1:
        return minute
    # Use fixed-hour aliases, avoiding Day resampling origin ambiguity.
    rule = f"{n}min"
    grouped = minute.resample(rule, label="right", closed="right")
    bars = grouped.agg({"high":"max", "low":"min", "close":"last"})
    count = grouped.close.count()
    bars.loc[count.ne(n), ["high","low","close"]] = np.nan
    return bars.loc[bars.index <= minute.index[-1]]


def log_true_range(bars):
    a = np.log(bars[["high","low","close"]])
    prev = a.close.shift()
    # Do not treat a gap as a valid one-bar true range.
    tr = pd.concat([a.high-a.low, (a.high-prev).abs(), (a.low-prev).abs()],
                   axis=1).max(axis=1, skipna=False)
    return (a.high-a.low), tr


def normalized_range(bars, frequency, atr_days):
    n = int(pd.Timedelta(days=atr_days)/pd.Timedelta(frequency))
    span, tr = log_true_range(bars)
    # Previous completed bars only; do not normalize the current shock
    # with an average that already includes that shock.
    atr = tr.rolling(n, min_periods=math.ceil(MIN_ATR_COVERAGE*n)).mean().shift()
    if len(atr) <= n:
        return pd.Series(np.nan, index=bars.index, name="normalized_range")
    atr.iloc[:n] = np.nan
    return (span/atr.where(atr>0)).rename("normalized_range")


def hawkes(range_series, frequency, half_life):
    """Exactly normalized exponential kernel, half-life in calendar time.

    With complete observations this is proportional to the video's
    exponential accumulation, up to initialization and fixed scaling.
    For missing slots ignore their value but retain their elapsed time.
    No indicator is published for an incomplete current bar.
    """
    hl = pd.Timedelta(half_life)/pd.Timedelta(frequency)
    if hl < 1:
        raise ValueError("Half-life must be >= one candle duration.")
    value = range_series.ewm(halflife=float(hl), adjust=True, ignore_na=False).mean()
    first = range_series.first_valid_index()
    if first is None:
        return range_series.copy()
    ready = range_series.index >= first + WARMUP_HALF_LIVES*pd.Timedelta(half_life)
    return value.where(ready & range_series.notna())
