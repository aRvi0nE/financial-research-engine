"""Intraday EMA / breakout / efficiency-ratio / session-noise entry study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from research.general.signal_study import StudySpec, SignalPanel, complete_time_bars

# Strategy definition, including the research inputs. Change here, not the engine.
REPRESENTATIONS = ("1min", "5min", "15min")
SPEEDS = (.5, .75, 1., 1.5, 2.)
ER_THRESHOLDS = (.2, .3, .4, .5, .6)
NOISE_SESSIONS = (7, 10, 14, 21, 28)
RETURN_WINDOWS = ("15min", "30min", "1h", "2h")
BASE_PERIODS = (16, 8, 20)  # EMA, breakout, ER
NY = "America/New_York"
ENTRY_FIRST = 9*60+40
ENTRY_LAST = 15*60
TARGET_LAST = 15*60+55
SESSION_OPEN = 9*60+30
SESSION_CLOSE = 16*60
BLOCK_DAYS = 84
ORIGINAL = {"speed":1., "er_threshold":.4, "noise_sessions":14}


def study_spec():
    return StudySpec(
        name="intraday_trend",
        representations=REPRESENTATIONS,
        axes={"speed":SPEEDS, "er_threshold":ER_THRESHOLDS,
              "noise_sessions":NOISE_SESSIONS},
        return_windows=RETURN_WINDOWS,
        block_days=BLOCK_DAYS,
        observe=observe,
    )


def utc_clock(dates, minutes):
    """Wall-clock NY dates and times, accounting for daylight saving."""
    return (dates+pd.to_timedelta(minutes,unit="min")).tz_localize(NY).tz_convert("UTC")


def observe(minute,frequency,configs):
    bars=complete_time_bars(minute,frequency)
    close=bars.close
    speed_values=sorted({c["speed"] for c in configs.values()})
    noise_values=sorted({int(c["noise_sessions"]) for c in configs.values()})
    # Trend indicators run continuously, including overnight/weekends.
    loose={}
    for speed in speed_values:
        ema_n,break_n,er_n=(int(n*speed) for n in BASE_PERIODS)
        ema=close.ewm(span=ema_n,adjust=False,min_periods=ema_n).mean()
        high=bars.high.rolling(break_n,min_periods=break_n).max().shift(1)
        low=bars.low.rolling(break_n,min_periods=break_n).min().shift(1)
        denom=close.diff().abs().rolling(er_n,min_periods=er_n).sum()
        numer=close.diff(er_n).abs()
        er=(numer/denom).mask(denom.eq(0),0.)
        # After gaps, require a contiguous warmup of the finite-window inputs.
        valid=(ema.notna()&ema.shift(1).notna()&high.notna()&low.notna()&
               er.notna()&close.rolling(ema_n+1,min_periods=ema_n+1).count().eq(ema_n+1))
        loose[speed]=(valid,(ema>ema.shift(1))&(close>ema)&(close>high),
                      (ema<ema.shift(1))&(close<ema)&(close<low),er)
    # BTC has no NY exchange closure. Define fixed Monday-Friday sessions
    # (including public holidays) in New York local time.
    local=bars.index.tz_convert(NY)
    dates=pd.bdate_range(local[0].date(),local[-1].date())
    # The minute starting at 09:30 is timestamped by its 09:31 close.
    session_open=minute.open.reindex(utc_clock(dates,SESSION_OPEN+1)).to_numpy()
    session_close=minute.close.reindex(utc_clock(dates,SESSION_CLOSE)).to_numpy()
    prior_close=pd.Series(session_close).shift(1).to_numpy()
    step=int(pd.Timedelta(frequency)/pd.Timedelta("1min"))
    slots=np.arange(((ENTRY_FIRST+step-1)//step)*step,ENTRY_LAST+1,step)
    clocks=(dates.to_numpy()[:,None]+pd.to_timedelta(slots,unit="min").to_numpy()[None,:])
    grid=pd.DatetimeIndex(clocks.ravel()).tz_localize(NY).tz_convert("UTC")
    # Same time of day in earlier sessions; no averaging in today's move.
    slot_close=close.reindex(grid).to_numpy().reshape(len(dates),len(slots))
    moves=pd.DataFrame(np.abs(slot_close/session_open[:,None]-1.))
    upper_anchor=np.maximum(session_open,prior_close)
    lower_anchor=np.minimum(session_open,prior_close)
    noise={}
    for n in noise_values:
        sigma=moves.rolling(n,min_periods=n).mean().shift(1).to_numpy()
        upper=upper_anchor[:,None]*(1.+sigma)
        lower=lower_anchor[:,None]*(1.-sigma)
        valid=np.isfinite(upper)&np.isfinite(lower)&np.isfinite(slot_close)
        noise[n]=(valid.ravel(),(slot_close>upper).ravel(),(slot_close<lower).ravel())
    # All settings of one candle size use exactly the same observation rows.
    idx=bars.index.get_indexer(grid)
    common=idx>=0
    safe_idx=np.maximum(idx,0)
    for valid,_,_,_ in loose.values():
        common &= valid.to_numpy()[safe_idx]
    for valid,_,_ in noise.values():
        common &= valid
    actual=grid[common]
    pos=safe_idx[common]
    if not len(actual):
        raise ValueError(f"No valid observations in {frequency}; check OHLC history.")
    day=np.repeat(np.arange(len(dates)),len(slots))[common]
    deadlines=utc_clock(dates,TARGET_LAST)[day]
    X=np.zeros((len(pos),len(configs)),dtype=np.int8)
    base={s:(long.to_numpy()[pos],short.to_numpy()[pos],er.to_numpy()[pos])
          for s,(_,long,short,er) in loose.items()}
    bands={n:(u[common],l[common]) for n,(_,u,l) in noise.items()}
    for j,c in enumerate(configs.values()):
        long,short,er=base[c["speed"]]
        up,down=bands[int(c["noise_sessions"])]
        efficient=er>c["er_threshold"]
        X[:,j]=(long&up&efficient).astype(np.int8)-(short&down&efficient).astype(np.int8)
    return SignalPanel(pd.DataFrame(X,index=actual,columns=list(configs)),deadlines)
