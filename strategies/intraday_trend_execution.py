"""Execution inputs for the intraday trend strategy."""
import numpy as np
import pandas as pd
from research.general.signal_study import complete_time_bars
from .intraday_trend import (NY, ENTRY_FIRST, TARGET_LAST, utc_clock, ORIGINAL)

# Fixed, not swept. ATR period is a reconstruction assumption.
ATR_LENGTH=14
INITIAL_ATR=2.
TRAIL_ATR=3.5
EXIT_VARIANTS=("fixed_stop","trailing_stop")
ORIGINAL_REPRESENTATION="5min"


def stop_distances(minute,representation):
    bars=complete_time_bars(minute,representation)
    prev=bars.close.shift(1)
    tr=pd.concat([bars.high-bars.low,(bars.high-prev).abs(),
                  (bars.low-prev).abs()],axis=1).max(axis=1,skipna=False)
    # Wilder-style recursive ATR, initialized with the first true range.
    atr=tr.ewm(alpha=1/ATR_LENGTH,adjust=False,min_periods=ATR_LENGTH).mean()
    atr=atr.where(tr.rolling(ATR_LENGTH,min_periods=ATR_LENGTH).count().eq(ATR_LENGTH))
    return INITIAL_ATR*atr,TRAIL_ATR*atr


def session_schedule(minute,left,right):
    """Common session schedule for all sleeves; flag incomplete OHLC days."""
    first_date=left.tz_convert(NY).date()
    last_date=(right-pd.Timedelta("1min")).tz_convert(NY).date()
    dates=pd.bdate_range(first_date,last_date)
    starts=utc_clock(dates,ENTRY_FIRST+1)
    closes=utc_clock(dates,TARGET_LAST)
    bounds=[]; missing=[]
    # Include the 09:41–15:55 completed minute rows; open of the
    # 09:41 row is the first possible fill (at 09:40).
    count=TARGET_LAST-ENTRY_FIRST
    for start,end in zip(starts,closes):
        if start<left or end>=right:
            continue
        day=end.normalize()
        a=minute.index.searchsorted(start); b=minute.index.searchsorted(end,side="right")
        ix=minute.index[a:b]
        complete=(len(ix)==count and ix[0]==start and ix[-1]==end and
                  (np.diff(ix.asi8)==60_000_000_000).all())
        if complete:
            bounds.append((day,start,end))
        else:
            missing.append(day)
            bounds.append((day,None,None))
    return bounds,missing


def spot_sleeve_execution(study,settings,variant):
    """Plug the existing intraday stop rules into the shared pipeline."""
    from dataclasses import asdict
    from research.general.pipeline import SessionSleeves
    from research.general.barrier_execution import sleeve_returns
    if variant not in EXIT_VARIANTS:
        raise ValueError("Specify a fixed or trailing stop execution policy.")
    def ledger(minute,fit):
        first=minute.index[0].ceil("D")
        last=minute.index[-1].floor("D")
        days=pd.date_range(first,last-pd.Timedelta("1d"),freq="D")
        bounds,_=session_schedule(minute,first,last)
        cols={}; ready=[]
        bank={c:item["value"] for c,item in fit.bank.items()}
        for rep in dict.fromkeys(r for r,c in fit.representatives):
            panel=study.observe(minute,rep,bank)
            if len(panel.signals): ready.append(panel.signals.index[0].ceil("D"))
            initial,trail=stop_distances(minute,rep)
            for r,c in fit.representatives:
                if r!=rep: continue
                returns,_=sleeve_returns(minute,panel.signals[c],initial,
                    trail if variant=="trailing_stop" else None,bounds,settings)
                cols[f"{r}|{c}"]=returns.reindex(days,fill_value=0.)
        result=pd.DataFrame(cols,index=days)
        if ready: result=result.loc[max(ready):]
        result.index=result.index+pd.Timedelta("1d")
        return result
    return SessionSleeves(ledger,dict(strategy=study.name,variant=variant,settings=asdict(settings),
                ATR_LENGTH=ATR_LENGTH,INITIAL_ATR=INITIAL_ATR,TRAIL_ATR=TRAIL_ATR))
