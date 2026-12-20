"""Price-derived target provider, independent of the statistical test."""
import numpy as np
import pandas as pd

HORIZONS = ("1h", "4h", "1d", "7d")
BASELINE_DAYS = 14
RETURN_MINUTES = 5


def relative_realized_volatility(close, events, horizons=HORIZONS,
                                 baseline_days=BASELINE_DAYS):
    """Future RMS 5m log return / past 14d RMS 5m log return.

    Both sides use EXACT event-aligned 5-minute returns. An event at 10:03
    uses 09:58->10:03 for the last prior return and 10:03->10:08 for the
    first future return, not a future-aligned bar. Require every endpoint.
    close is a regular UTC minute index, missing prices as NaN.
    """
    minute = pd.Timedelta(minutes=1)
    k = RETURN_MINUTES
    lookback = int(pd.Timedelta(days=baseline_days)/(k*minute))
    hsteps = [int(pd.Timedelta(h)/(k*minute)) for h in horizons]
    if any(pd.Timedelta(h) != s*k*minute or s < 1 for h,s in zip(horizons,hsteps)):
        raise ValueError("Each horizon must be a positive multiple of 5 minutes.")
    pos = close.index.get_indexer(events)
    if (pos<0).any():
        raise ValueError("CUSUM events must lie on the source minute grid.")
    values = np.log(close.to_numpy(dtype=float))
    out = np.full((len(events),len(hsteps)), np.nan)
    for phase in range(k):
        rows = np.flatnonzero(pos % k == phase)
        if not len(rows):
            continue
        prices = values[phase::k]
        returns = np.diff(prices)
        valid = np.isfinite(returns)
        squares = np.where(valid, returns*returns, 0.)
        prefix = np.r_[0., np.cumsum(squares)]
        counts = np.r_[0, np.cumsum(valid,dtype=np.int64)]
        q = (pos[rows]-phase)//k
        # prefix[q] sums return intervals up to the price at index q.
        eligible = (q>=lookback)&(q+max(hsteps)<len(prices))
        rows = rows[eligible]
        q = q[eligible]
        past_sum = prefix[q]-prefix[q-lookback]
        past_ok = (counts[q]-counts[q-lookback]==lookback)&(past_sum>0)
        denom = np.sqrt(np.maximum(past_sum,0.)/lookback)
        for j,h in enumerate(hsteps):
            future_sum = prefix[q+h]-prefix[q]
            ok = past_ok & (counts[q+h]-counts[q]==h) & (future_sum>=0)
            out[rows[ok],j] = np.sqrt(future_sum[ok]/h)/denom[ok]
    return pd.DataFrame(out,index=events,columns=list(horizons))
