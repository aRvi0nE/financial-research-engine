"""Index-based market time for ANY chronological source of completed observations.

A market day is a declared, fixed number of native observations. Actual UTC
timestamps are retained separately. The artificial index is an internal
coordinate only, never a timezone, trading date, or price interpolation.
"""
from numbers import Integral
import numpy as np
import pandas as pd

DAY_NS=86_400_000_000_000
ORIGIN=pd.Timestamp("2000-01-01",tz="UTC")


def sequence_index(n, observations_per_day):
    """Right-closed market days; row 1 is the first completed observation.

    Integer arithmetic ensures T(i+k*N) == T(i)+k days EXACTLY, even
    when DAY_NS is not divisible by N.
    """
    if not isinstance(observations_per_day,Integral) or not 1<=observations_per_day<=DAY_NS:
        raise ValueError("observations_per_day must be a positive integer.")
    if not isinstance(n,Integral) or n<1:
        raise ValueError("Expect at least one source observation.")
    n=int(n); d=int(observations_per_day)
    # Ensure integer multiplication and datetime range cannot overflow.
    if d>np.iinfo(np.int64).max//DAY_NS:
        raise ValueError("Market-day observation count too large for exact arithmetic.")
    if (n//d+1)*DAY_NS > pd.Timestamp.max.value-ORIGIN.value:
        raise ValueError("Sequence exceeds datetime range.")
    rows=np.arange(1,n+1,dtype=np.int64)
    whole, remainder=np.divmod(rows,d)
    return pd.DatetimeIndex(pd.to_datetime(ORIGIN.value+whole*DAY_NS+
                               remainder*DAY_NS//d,utc=True),name="timestamp")


def to_market_prices(frame, observations_per_day):
    """Keep immutable real timestamps separately; advance only on observed rows."""
    real=pd.DatetimeIndex(frame.index).as_unit("ns")
    if (real.tz is None or real.hasnans or real.has_duplicates
        or not real.is_monotonic_increasing or not len(real)):
        raise ValueError("Expected chronological unique observed source timestamps.")
    virtual=frame.copy()
    virtual.index=sequence_index(len(frame),observations_per_day)
    return virtual.reset_index(),real
