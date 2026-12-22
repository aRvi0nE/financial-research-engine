"""Frozen horizon selection from pre-discovery holding durations, never returns."""
import math
import numpy as np
import pandas as pd

def duration_summary(hours, closed):
    """Kaplan–Meier quantiles, right-censor at calibration end.

    Closed-trade arithmetic mean is descriptive, not an estimate of uncensored
    mean if censoring is present. Nonidentifiable quantiles are None.
    """
    t=np.asarray(hours,float); e=np.asarray(closed,bool)
    if t.ndim!=1 or t.shape!=e.shape or not np.isfinite(t).all() or (t<0).any():
        raise ValueError("Invalid holding durations.")
    n=len(t); k=int(e.sum())
    ans=dict(entries=n,completed=k,censored=n-k,censored_fraction=(n-k)/n if n else None,
             completed_mean_hours=float(t[e].mean()) if k else None)
    qs={x:None for x in (10,25,50,75,90)}
    if n:
        order=np.argsort(t,kind="stable"); t=t[order]; e=e[order]
        starts=np.r_[0,np.flatnonzero(np.diff(t))+1]
        exits=np.add.reduceat(e.astype(int),starts)
        survival=np.cumprod(1-exits/(n-starts))
        for q in qs:
            hits=np.flatnonzero(survival<=1-q/100+1e-12)
            if len(hits): qs[q]=float(t[starts[hits[0]]])
    ans.update({f"km_p{q}_hours":v for q,v in qs.items()})
    return ans

def horizon_grid(medians,representation):
    """Seven predeclared factors, rounded half-up to positive whole candles."""
    step=pd.Timedelta(representation)
    if step<=pd.Timedelta(0): raise ValueError("Positive candle duration required.")
    m=np.asarray(medians,float)
    if not len(m): return (),None
    if not np.isfinite(m).all() or (m<0).any(): raise ValueError("Invalid candidate medians.")
    a,b,c=np.quantile(m,[.25,.5,.75])
    raw=[a/4,a/2,a,b,c,2*c,4*c]
    bar_hours=step/pd.Timedelta("1h")
    bars=sorted({max(1,math.floor(x/bar_hours+.5)) for x in raw})
    # canonical duration strings shared across representations
    def label(n):
        d=step*n
        if d%pd.Timedelta("1d")==pd.Timedelta(0): return f"{int(d/pd.Timedelta('1d'))}d"
        if d%pd.Timedelta("1h")==pd.Timedelta(0): return f"{int(d/pd.Timedelta('1h'))}h"
        if d%pd.Timedelta("1min")==pd.Timedelta(0): return f"{int(d/pd.Timedelta('1min'))}min"
        return str(d)
    return tuple(map(label,bars)),dict(p25_hours=float(a),p50_hours=float(b),p75_hours=float(c),
                                      candidate_count=len(m),unrounded_hours=[float(x) for x in raw])

def build_plan(study,calibration,configs,representations,contrasts,minimum_block_days):
    """Compute each side's plan, union by representation to share maxT family."""
    side_map={"bullish_vs_zero":1,"bearish_vs_zero":-1}
    if not set(contrasts)<=side_map.keys() or not contrasts:
        raise ValueError("Adaptive horizons require explicit side-versus-zero contrasts.")
    records=[]; own={c:{} for c in contrasts}; details={}
    for r in representations:
        values=study.holding_durations(calibration,r,configs)
        for contrast in contrasts:
            medians=[]
            for cid,params in configs.items():
                hours,closed=values[(cid,side_map[contrast])]
                stats=duration_summary(hours,closed)
                usable=stats["completed"]>=2 and stats["km_p50_hours"] is not None
                records.append(dict(representation=r,contrast=contrast,candidate_id=cid,
                                    **params,**stats,used_for_horizon_plan=usable))
                if usable: medians.append(stats["km_p50_hours"])
            hs,summary=horizon_grid(medians,r)
            own[contrast][r]=hs
            details.setdefault(contrast,{})[r]=dict(horizons=list(hs),quantiles=summary,
                excluded_candidates=len(configs)-len(medians))
    union={r:tuple(sorted({h for c in contrasts for h in own[c][r]},key=pd.Timedelta))
           for r in representations}
    all_h=tuple(sorted({h for hs in union.values() for h in hs},key=pd.Timedelta))
    block=max(minimum_block_days,math.ceil(2*max(map(pd.Timedelta,all_h))/pd.Timedelta("1d"))) if all_h else minimum_block_days
    return records,own,union,all_h,block,details
