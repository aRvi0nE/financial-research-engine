"""Observation-count sampling, using the existing diagnostic and Pareto routines.

All duration settings are market-day-equivalents; candle sizes are explicit
native observation counts. Original activity bar algorithm and past-only
adaptive thresholds are retained.
"""
import numpy as np
import pandas as pd
from research import sampling
from research.market_clock import ORIGIN,sequence_index


def rank_market_sampling(data,*,frequencies,calibration_fraction,adaptive_days,
                         return_bars,observations_per_day,observations_per_bar,
                         market_week_days,market_month_days):
    d=int(observations_per_day)
    if d<1 or adaptive_days<1 or not 0<=calibration_fraction<1:
        raise ValueError("Invalid market-day calibration settings.")
    if market_week_days<1 or market_month_days<1:
        raise ValueError("Diagnostic period lengths must be positive.")
    x,unavailable=sampling._prepare(data,"bars","timestamp",None,None,
                                     "close","volume","quote_volume","trade_count")
    if not x.index.equals(sequence_index(len(x),d)):
        raise ValueError("Market sampler requires the exact source sequence clock.")
    days=len(x)//d
    calibration_days=max(int(np.ceil(days*calibration_fraction)),adaptive_days)
    if calibration_days>=days:
        raise ValueError("Insufficient complete market days.")
    a=calibration_days*d; b=days*d
    history=x.iloc[:b]; evaluation=history.iloc[a:]
    start=ORIGIN+pd.Timedelta(days=calibration_days)
    end=ORIGIN+pd.Timedelta(days=days)
    history_ids=np.arange(b,dtype=np.int64)//d
    eval_ids=history_ids[a:]
    def edges(k):
        return pd.date_range(start,end,freq=f"{k}D")
    weeks=edges(market_week_days); months=edges(market_month_days)
    prior_activity={
        method:sampling._rolling_previous_sum(
            np.bincount(history_ids,weights=history[method].to_numpy(dtype=float),minlength=days),
            adaptive_days)
        for method in ("volume","tick","dollar") if method in history}
    groups=[]; chosen={}; selected={}
    for f in frequencies:
        k=observations_per_bar[f]
        if not isinstance(k,(int,np.integer)) or k<1:
            raise ValueError("Candle sizes must be positive native observation counts.")
        # Sequential fixed-size groups anchored to origin. No partial bar
        # straddling calibration boundary or incomplete bar at the end.
        ends=np.arange(k,b+1,k,dtype=np.int64)-1
        ref=history.close.iloc[ends]
        time_bars=ref.iloc[np.flatnonzero(ends-k+1>=a)]
        prior_count=sampling._rolling_previous_sum(
            np.bincount(history_ids[ends],minlength=days),adaptive_days)
        methods=("time",) if k==1 else sampling.PREFERENCE
        rows=[]; series={}
        for method in methods:
            row=dict(method=method,status="unavailable",reason="",threshold=np.nan,bars=0,
                     bar_ratio_to_time=np.nan,construction="sequence-count" if method=="time" else
                     "approximate-from-observed-candles")
            if method in unavailable:
                row["reason"]=unavailable[method]
            else:
                try:
                    if method=="time":
                        bars=time_bars
                    else:
                        thresholds=sampling._adaptive_thresholds(prior_activity[method],prior_count,method)
                        bars,used=sampling.adaptive_activity_bars(evaluation,method,eval_ids,thresholds)
                        if len(used): row["threshold"]=float(np.median(used))
                    row["bars"]=len(bars)
                    if len(time_bars): row["bar_ratio_to_time"]=len(bars)/len(time_bars)
                    row.update(sampling._diagnostics(bars,start,end,week_edges=weeks,month_edges=months))
                    row["status"]="ok"
                    series[method]=bars
                except ValueError as exc:
                    row["reason"]=str(exc)
            rows.append(row)
        table=pd.DataFrame(rows).set_index("method")
        for metric in sampling.METRICS:
            if metric not in table: table[metric]=np.nan
        valid=table[table.status=="ok"]
        invalid=table[table.status!="ok"].copy()
        invalid["rank"]=pd.NA; invalid["pareto_front"]=pd.NA; invalid["selected"]=False
        if not valid.empty:
            ranked=sampling.pareto_rank(valid)
            method=ranked.index[0]
            chosen[f]=str(method)
            selected[f]=series[method]
            table=pd.concat([ranked,invalid])
        else:
            chosen[f]=None
            table=invalid
        table=table.reset_index()
        table.insert(0,"frequency",f)
        groups.append(table)
    ranking=pd.concat(groups,ignore_index=True)
    if not selected:
        raise ValueError("No market-time sampling configuration had defined diagnostics.")
    ranking.attrs=dict(selected_methods=chosen,ranked_methods=int((ranking.status=="ok").sum()),
        reference_frequencies=list(frequencies),observations_per_bar=dict(observations_per_bar),
        observations_per_day=d, market_week_days=market_week_days,market_month_days=market_month_days,
        calibration_fraction=calibration_fraction,adaptive_days=adaptive_days,
        calibration_start=ORIGIN.isoformat(),calibration_end=start.isoformat(),evaluation_end=end.isoformat(),
        clock="synthetic_observation_sequence",calibration_rows=a,complete_history_rows=b,
        complete_market_days=days)
    return (ranking,selected) if return_bars else ranking


def continue_market_sampling(data, recorded, configurations):
    """Continue frozen count/activity construction, no method re-ranking."""
    d=int(recorded["observations_per_day"])
    x,unavailable=sampling._prepare(data,"bars","timestamp",None,None,
                                     "close","volume","quote_volume","trade_count")
    if not x.index.equals(sequence_index(len(x),d)):
        raise ValueError("Market continuation requires exact original clock.")
    a=int(recorded["calibration_rows"])
    b=len(x)
    ids=np.arange(b,dtype=np.int64)//d
    days=int(ids[-1])+1
    evaluation=x.iloc[a:]
    prior_activity={}
    out={}
    for f in dict.fromkeys(r for r,_ in configurations):
        method=recorded["selected_methods"][f]
        if method is None:
            raise ValueError("No frozen method for "+f)
        k=int(recorded["observations_per_bar"][f])
        ends=np.arange(k,b+1,k,dtype=np.int64)-1
        if method=="time":
            out[f]=x.close.iloc[ends[ends-k+1>=a]]
        else:
            if method in unavailable or method not in x:
                raise ValueError("Frozen activity is unavailable: "+method)
            if method not in prior_activity:
                prior_activity[method]=sampling._rolling_previous_sum(
                    np.bincount(ids,weights=x[method].to_numpy(dtype=float),minlength=days),
                    int(recorded["adaptive_days"]))
            counts=sampling._rolling_previous_sum(np.bincount(ids[ends],minlength=days),
                                                 int(recorded["adaptive_days"]))
            thresholds=sampling._adaptive_thresholds(prior_activity[method],counts,method)
            out[f],_=sampling.adaptive_activity_bars(evaluation,method,ids[a:],thresholds)
    return out
