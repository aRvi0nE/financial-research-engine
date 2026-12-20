"""NQ version of the existing intraday trend strategy: calendar adapter only."""
from dataclasses import replace
import numpy as np
import pandas as pd
from research.general.signal_study import SignalPanel, complete_time_bars
from strategies.intraday_trend import (
    study_spec as original_spec, utc_clock, NY, ENTRY_FIRST, ENTRY_LAST,
    TARGET_LAST, SESSION_OPEN, SESSION_CLOSE, BASE_PERIODS,
)


def study_spec():
    # Keep every grid and statistical parameter in the original strategy.
    return replace(original_spec(), name="intraday_trend_nq", observe=observe)


def refinement_spec():
    """Strategy-owned axes and allowable interpolated settings."""
    from research.general.parameter_refinement import (
        AxisRefinement, RefinementSpec, refined_axis,
    )
    rules = {
        "speed": AxisRefinement(subdivisions=5, scale="linear"),
        "er_threshold": AxisRefinement(subdivisions=5, scale="linear"),
        "noise_sessions": AxisRefinement(subdivisions=5, scale="linear", integer=True),
    }
    # The indicator provider converts linked lookbacks to integer periods.
    # Check that every refined speed represents a distinct effective setting.
    speeds = refined_axis(study_spec().axes["speed"], rules["speed"])
    effective = [tuple(int(n*x) for n in BASE_PERIODS) for x in speeds]
    if len(set(effective)) != len(effective):
        raise ValueError("Refinement would count duplicate effective linked lookbacks.")
    return RefinementSpec(axes=rules)


def cash_schedule(index):
    import pandas_market_calendars as mcal

    local = index.tz_convert(NY)
    # NYSE serves as the US regular cash-equity calendar proxy, NOT CME hours.
    # Explicitly retain the regular session even if the package supports
    # extended/overnight equity trading sessions.
    return mcal.get_calendar("NYSE").schedule(
        start_date=str(local[0].date()), end_date=str(local[-1].date()),
        market_times=["market_open", "market_close"],
    )


def session_anchors(minute, schedule):
    """Use prior scheduled close, never a future or fabricated observation."""
    schedule = schedule.sort_index()
    opens = pd.DatetimeIndex(schedule.market_open).tz_convert("UTC").as_unit("ns")
    closes = pd.DatetimeIndex(schedule.market_close).tz_convert("UTC").as_unit("ns")
    if opens.has_duplicates or closes.has_duplicates or (opens >= closes).any():
        raise ValueError("Invalid cash schedule.")
    dates = opens.tz_convert(NY).tz_localize(None).normalize()
    l_open = opens.tz_convert(NY)
    l_close = closes.tz_convert(NY)
    full = ((l_open.hour * 60 + l_open.minute == SESSION_OPEN) &
            (l_close.hour * 60 + l_close.minute == SESSION_CLOSE))
    # Completed minute starting at scheduled open is timestamped open + 1m.
    open_px = minute.open.reindex(opens + pd.Timedelta("1min")).to_numpy()
    close_px = minute.close.reindex(closes).to_numpy()
    prior_px = pd.Series(close_px).shift(1).to_numpy()
    return dates[full], open_px[full], prior_px[full]


def observe(minute,frequency,configs,*,schedule=None,bar_builder=complete_time_bars):
    bars=bar_builder(minute,frequency)
    close=bars.close
    speed_values=sorted({c["speed"] for c in configs.values()})
    noise_values=sorted({int(c["noise_sessions"]) for c in configs.values()})
    # Trend indicators use all available futures history, including overnight.
    # Missing bars remain unavailable; the existing warmup rules are unchanged.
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
    # Schedule is the cash-equity market session, not the CME futures clock.
    # Prior session's *scheduled actual closing time* is used even if early.
    # Only normal 09:30–16:00 sessions participate in the noise history and
    # supply entry observations. This known calendar choice avoids mixing
    # shortened-day observations into the original fixed clock-slot strategy.
    if schedule is None:
        schedule = cash_schedule(minute.index)
    dates, session_open, prior_close = session_anchors(minute, schedule)
    if not len(dates):
        raise ValueError("No normal US cash-market sessions found.")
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
    # Predictions and outcomes still require an actual traded minute close.
    common=(idx>=0)&grid.isin(minute.index)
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
