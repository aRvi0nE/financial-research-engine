"""Entry-filtered Donchian variants. Statistical engine remains unchanged."""
from dataclasses import replace
import hashlib
import math
import numpy as np
import pandas as pd

from strategies.definitions import donchian_spec
from strategies.hawkes_volatility import (
    time_bars, normalized_range, hawkes, MIN_ATR_COVERAGE, WARMUP_HALF_LIVES)

# Fixed from the standalone study's two distinct correlation representatives.
VOLATILITY_CANDLE = "15min"
ATR_DAYS = (14, 28)
HALF_LIFE = "12h"
ENTRY_THRESHOLD = 1.0


def _ewma_relative(bars, days):
    """Past EWMA RMS log return / preceding rolling RMS log return.

    Same 15-minute time bars and reference durations as the Hawkes filter.
    Retain missing bar slots, require valid adjacent closes for a return,
    and exclude current return from its rolling denominator.
    """
    step = pd.Timedelta(VOLATILITY_CANDLE)
    hl = pd.Timedelta(HALF_LIFE)/step
    n = int(pd.Timedelta(days=days)/step)
    squares = np.log(bars.close).diff().pow(2)
    ref = squares.rolling(n,min_periods=math.ceil(MIN_ATR_COVERAGE*n)).mean().shift()
    ref.iloc[:n] = np.nan
    relative = np.sqrt(squares.ewm(halflife=float(hl),adjust=True,ignore_na=False).mean()
                       /ref.where(ref>0))
    first = ref.where(squares.notna()).first_valid_index()
    if first is None:
        return pd.Series(np.nan,index=bars.index)
    ready = bars.index >= first + WARMUP_HALF_LIVES*pd.Timedelta(HALF_LIFE)
    return relative.where(ready & squares.notna())


def volatility_indicators(observed):
    """Build both gates once, solely from completed source OHLC observations."""
    minute = observed.reindex(pd.date_range(observed.index[0],observed.index[-1],freq="1min"))
    bars = time_bars(minute,VOLATILITY_CANDLE)
    hs = [hawkes(normalized_range(bars,VOLATILITY_CANDLE,d),
                 VOLATILITY_CANDLE,HALF_LIFE) for d in ATR_DAYS]
    es = [_ewma_relative(bars,d) for d in ATR_DAYS]
    # Both component values must be known, not forward-filled across gaps.
    return pd.DataFrame({
        "hawkes": pd.concat(hs,axis=1).mean(axis=1,skipna=False),
        "ewma": pd.concat(es,axis=1).mean(axis=1,skipna=False),
    })


def _filtered_state(close, lookback, gate):
    """Enter a direction on a qualified breakout, exit on opposite breakout.

    Ordinary channel boundaries are unchanged. During a directional regime,
    the first qualifying breakout activates that direction. Repeated same
    direction breakouts with low volatility do not close an open position.
    An opposite breakout always terminates the prior position, regardless
    of whether the new direction qualifies. A rejected breakout in a
    not-yet-active regime leaves a neutral forecast of zero.
    """
    duration = pd.Timedelta(lookback)
    window = close.rolling(duration,closed="left",min_periods=1)
    ready = close.index >= close.index[0]+duration
    prices = close.to_numpy(dtype=float)
    up = ready & (prices>window.max().to_numpy())
    down = ready & (prices<window.min().to_numpy())
    ix = np.flatnonzero(up|down)
    result = np.full(len(close),np.nan,dtype=float)
    if not len(ix):
        return pd.Series(result,index=close.index,name="signal")
    directions = np.where(up[ix],1.,-1.)
    # Latest scheduled completed 15-minute bar at the exact breakout time.
    at = gate.index.searchsorted(close.index[ix],side="right")-1
    allowed = np.zeros(len(ix),dtype=bool)
    known = at>=0
    values = gate.to_numpy(dtype=float)
    allowed[known] = np.isfinite(values[at[known]]) & (values[at[known]]>ENTRY_THRESHOLD)
    # A regime begins at each raw opposite breakout. Within that regime,
    # activate once any qualifying breakout has occurred, then persist.
    order = np.arange(len(ix))
    switches = np.r_[True,directions[1:]!=directions[:-1]]
    regime_start = np.maximum.accumulate(np.where(switches,order,-1))
    last_allowed = np.maximum.accumulate(np.where(allowed,order,-1))
    result[ix] = np.where(last_allowed>=regime_start,directions,0.)
    return pd.Series(result,index=close.index,name="signal").ffill()


def volatility_donchian_spec(kind, gate, base=None):
    """Bind causal auxiliary data in the strategy, not in the research engine."""
    if kind not in ("hawkes","ewma"):
        raise ValueError("Unsupported volatility filter.")
    if not isinstance(gate,pd.Series) or not gate.index.is_monotonic_increasing or gate.index.has_duplicates:
        raise ValueError("Need a chronological, unique completed-bar volatility series.")
    base = donchian_spec() if base is None else base
    digest = hashlib.sha256(pd.util.hash_pandas_object(gate,index=True).to_numpy().tobytes()).hexdigest()

    def forecast(close,lookback):
        return _filtered_state(close,lookback,gate)

    return replace(base,name=f"donchian_{kind}_entry_filter",forecast=forecast,
                   forecast_at=None,reference_forecast=None,
                   version=f"{base.version}-entry-v1-{kind}-{digest}")
