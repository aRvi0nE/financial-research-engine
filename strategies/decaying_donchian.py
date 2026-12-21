"""Donchian breakout with matched full-strength and linear decay windows."""
import numpy as np
import pandas as pd

from research.general.spec import StrategySpec, ParameterSweep
from strategies.definitions import _donchian_grid, ORIGINAL_FREQUENCIES
from strategies.donchian import _donchian

HORIZONS=(1,7,30,90)


def _breakouts(close,lookback):
    duration=pd.Timedelta(lookback)
    w=close.rolling(duration,closed="left",min_periods=1)
    ready=close.index>=close.index[0]+duration
    # Identical inequalities and warm-up to the original Donchian forecast.
    up=ready&(close.to_numpy()>w.max().to_numpy())
    down=ready&(close.to_numpy()<w.min().to_numpy())
    i=np.flatnonzero(up|down)
    return close.index.as_unit("ns").asi8[i],np.where(up[i],1.,-1.)


def forecast_at(close,parameters,times,side):
    """Age from each new actual breakout; query time, not bar count.

    A new same-direction breakout also resets the clock. At evaluation
    execution uses only breakouts at strictly earlier completed bars.
    """
    query=pd.DatetimeIndex(times).as_unit("ns").asi8
    out=np.full((len(query),len(parameters)),np.nan,dtype=float)
    groups={}
    for j,(lookback,h) in enumerate(parameters):
        if h not in HORIZONS:
            raise ValueError("Unexpected degradation horizon.")
        groups.setdefault(lookback,[]).append((j,h))
    for lookback,settings in groups.items():
        t,direction=_breakouts(close,lookback)
        k=np.searchsorted(t,query,side=side)-1
        known=k>=0
        if not known.any():
            continue
        age=query[known]-t[k[known]]
        sign=direction[k[known]]
        for j,h in settings:
            scale=np.clip(2.-age/float(pd.Timedelta(days=h).value),0.,1.)
            out[known,j]=sign*scale
    return out


def forecast(close,parameter):
    return pd.Series(forecast_at(close,(parameter,),close.index,"right")[:,0],
                     index=close.index,name="signal")


def degrading_donchian_spec():
    hours=_donchian_grid()
    return StrategySpec(
        name="degrading_donchian",
        forecast=forecast,
        forecast_at=forecast_at,
        reference_forecast=_donchian,
        sweeps=tuple(
            ParameterSweep(
                name=f"decay_after_{h}d",
                values=tuple((f"{n}h",h) for n in hours),
                coordinates=hours,
                labels=tuple(f"{n}h / decay {h}d" for n in hours),
                return_horizon_days=h,
                reference_values=tuple(f"{n}h" for n in hours),
                coordinate_to_value=lambda n,h=h:(f"{int(n)}h",h),
                coordinate_to_reference=lambda n:f"{int(n)}h",
                refinement_scale="log",refinement_integer=True,
            ) for h in HORIZONS
        ),
        version="matched-linear-v1",
        frequencies=ORIGINAL_FREQUENCIES,
    )
