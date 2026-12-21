"""Example strategy definitions; the engine does not import these."""
import numpy as np
import pandas as pd

from strategies.donchian import DEFAULT_LOOKBACKS, _donchian
from research.general.spec import StrategySpec, ParameterSweep


ORIGINAL_FREQUENCIES = ("1min", "5min", "15min", "1h", "4h")
LARGE_FREQUENCIES = ("12h", "24h", "48h", "72h", "168h")

# Change only this line when comparing Donchian candle families.
DONCHIAN_FREQUENCIES = ORIGINAL_FREQUENCIES + LARGE_FREQUENCIES

def donchian_parameter_allowed(frequency, lookback):
    # Three nominal reference periods; irregular activity bars vary in length.
    return pd.Timedelta(lookback) >= 3 * pd.Timedelta(frequency)


def _donchian_grid():
    coarse=[int(pd.Timedelta(p)/pd.Timedelta(hours=1)) for p in DEFAULT_LOOKBACKS]
    hours=[]
    for a,b in zip(coarse[:-1],coarse[1:]):
        hours.extend(np.rint(np.geomspace(a,b,6)[:-1]).astype(int).tolist())
    hours.append(coarse[-1])
    if len(hours)!=76 or sorted(set(hours))!=hours:
        raise ValueError("Invalid frozen lookback grid.")
    return tuple(hours)


def hours_parameter(n):
    return f"{int(n)}h"

def donchian_spec():
    hours=_donchian_grid()
    return StrategySpec(
        name="donchian_signal",forecast=_donchian,
        sweeps=(ParameterSweep("lookback",tuple(f"{n}h" for n in hours),hours,
                    coordinate_to_value=hours_parameter, refinement_scale="log", refinement_integer=True),),
        version="frozen-76-min3",
        frequencies=DONCHIAN_FREQUENCIES,
        parameter_allowed=donchian_parameter_allowed)


def moving_average_forecast(close,parameter):
    """Example only: price above/below trailing moving average."""
    duration=pd.Timedelta(parameter)
    avg=close.rolling(duration,closed="left",min_periods=1).mean()
    ready=(close.index>=close.index[0]+duration)&avg.notna()
    signal=pd.Series(np.nan,index=close.index,dtype=float)
    signal.loc[ready]=np.where(close.loc[ready]>avg.loc[ready],1.0,-1.0)
    return signal


def moving_average_spec(parameters,coordinate_hours,frequencies=ORIGINAL_FREQUENCIES, *, coordinate_to_value=None):
    return StrategySpec(
        name="moving_average_direction",forecast=moving_average_forecast,
        sweeps=(ParameterSweep("lookback",tuple(parameters),tuple(coordinate_hours),
                    coordinate_to_value=coordinate_to_value, refinement_scale="log", refinement_integer=True),),
        version="1",frequencies=tuple(frequencies))
