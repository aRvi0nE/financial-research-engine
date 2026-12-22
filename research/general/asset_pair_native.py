"""Signal state aggregation and dimensionless net pair replay."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import tempfile
import subprocess
import numpy as np
import pandas as pd
from .perpetual_native import Mat
from .pipeline import ExecutionBlocked


def filled_intervals(event,active,beta,valid,first,last_trade,deadline):
    """Actual entry opportunities, causal beta and pending exit retries.

    Entry waits exactly one native bar as declared by the intent provider;
    a missed entry is discarded, never executed later. An exit at a missing
    price waits for the next executable paired close. Intervals end at the
    mandatory boundary, whose actual liquidation is checked by the ledger.
    """
    event=np.asarray(event,bool);active=np.asarray(active,bool)
    beta=np.asarray(beta,float);valid=np.asarray(valid,bool)
    n=len(valid)
    if any(v.shape!=(n,) for v in (event,active,beta)): raise ValueError("Invalid signal intents.")
    triggers=np.flatnonzero(~active|event)
    fills=np.flatnonzero(valid)
    done=[]; free=0
    for i in np.flatnonzero(event&active&valid&np.isfinite(beta)&(beta>0)):
        if i<free or i<first: continue
        if i>=last_trade or i>=deadline: break
        j=np.searchsorted(triggers,i,side="right")
        exit_at=n
        if j<len(triggers):
            k=np.searchsorted(fills,triggers[j])
            if k<len(fills): exit_at=int(fills[k])
        stop=min(exit_at,last_trade)
        done.append((int(i),int(stop),float(beta[i])))
        free=exit_at
    return np.asarray(done,dtype=float).reshape(-1,3)


def aggregate_targets(n, intervals, sides, weights):
    """F=sum(w_i*s_i). Gross target=|F|; beta is weighted across active
    signals aligned with the net direction (fixed at each signal's entry).
    Opposite signals cancel; zero forecast is exactly flat.
    """
    weights=np.asarray(weights,float)
    if len(intervals)!=len(sides) or len(weights)!=len(sides) or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1):
        raise ValueError("Invalid signal weights.")
    if not set(sides)<={-1,1}: raise ValueError("Invalid signal directions.")
    delta=np.zeros((n+1,4))
    for iv,side,w in zip(intervals,sides,weights):
        if not w or not len(iv): continue
        a,b=iv[:,:2].astype(int).T
        if (a<0).any() or (b>n).any() or (b<=a).any() or not np.isfinite(iv[:,2]).all() or (iv[:,2]<=0).any():
            raise ValueError("Invalid filled intervals.")
        j=0 if side==1 else 2
        np.add.at(delta[:,j],a,w);np.add.at(delta[:,j],b,-w)
        np.add.at(delta[:,j+1],a,w*iv[:,2]);np.add.at(delta[:,j+1],b,-w*iv[:,2])
    np.cumsum(delta,axis=0,out=delta)
    long,lb,short,sb=delta[:-1].T
    # Guard against roundoff from repeated add/remove; no economic threshold.
    f=np.clip(long-short,-1.,1.)
    f[np.abs(f)<1e-12]=0.
    m=np.where(f>0,long,short)
    b=np.divide(np.where(f>0,lb,sb),m,out=np.zeros(n),where=(f!=0)&(m>0))
    if ((f!=0)&(~np.isfinite(b)|(b<=0))).any(): raise ValueError("Invalid aggregated hedge ratio.")
    alt=f/(1+b)
    target=np.column_stack((-alt*b,alt))
    return target


@lru_cache(maxsize=1)
def _load():
    root=tempfile.TemporaryDirectory(prefix="asset_pair_native_")
    target=Path(root.name)/"replay.so"
    subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared","-ffp-contract=off",
                    str(Path(__file__).with_name("_asset_pair_replay.cpp")),"-o",str(target)],check=True)
    lib=C.CDLL(str(target));fn=lib.replay_asset
    ip=C.POINTER(C.c_int64);dp=C.POINTER(C.c_double)
    fn.argtypes=[C.POINTER(Mat),C.c_int64,C.c_double,C.c_double,C.c_int64,C.c_int64,ip,C.c_int64,
                 dp,ip,dp,ip,ip,ip]
    fn.restype=C.c_int
    return root,lib,fn


def replay_asset(prices,target,rate,seen,fresh,zero_volume,first,deadline,
                 settings,index,symbols,frequency):
    p=np.asarray(prices,float);n=len(p)
    if n<2 or p.shape!=(n,2) or not 0<=settings.cost<1: raise ValueError("Invalid net pair input.")
    arrays=[p]
    for v,dtype in ((target,float),(rate,float),(seen,bool),(fresh,bool),(zero_volume,bool)):
        a=np.asarray(v,dtype=dtype)
        if a.shape!=p.shape: raise ValueError("Invalid net pair array.")
        arrays.append(a)
    if not np.isfinite(arrays[1]).all() or (np.abs(arrays[1]).sum(axis=1)>1+1e-10).any():
        raise ValueError("Net target exceeds unit gross exposure.")
    if (arrays[1][:,0]*arrays[1][:,1]>0).any():
        raise ValueError("Net pair legs must oppose each other.")
    mats=(Mat*6)(*(Mat(a.ctypes.data,a.strides[0]//a.itemsize,a.strides[1]//a.itemsize) for a in arrays))
    first=np.ascontiguousarray(first,dtype=np.int64)
    if first.shape!=(2,): raise ValueError("Invalid funding start.")
    curve=np.empty(n);counts=np.zeros(8,np.int64);stats=np.zeros(6)
    missing=np.zeros(2,np.int64);bad=missing.copy();i=np.zeros(1,np.int64)
    ip=lambda a:a.ctypes.data_as(C.POINTER(C.c_int64))
    dp=lambda a:a.ctypes.data_as(C.POINTER(C.c_double))
    _,_,fn=_load()
    result=fn(mats,n,settings.cost,settings.maintenance_fraction,n-2,
              bool(settings.allow_missing_funding_price_proxy),ip(first),int(deadline),
              dp(curve),ip(counts),dp(stats),ip(missing),ip(bad),ip(i))
    if result:
        names=", ".join(symbols[j] for j in np.flatnonzero(bad))
        msg={1:"Open pair reached contract settlement",2:"Missing funding coverage on held legs",
             3:"Missing price at funding settlement",4:"Cannot liquidate at phase/margin boundary",
             5:"Missing funding history at prospective resize or entry"}
        raise ExecutionBlocked(f"{msg.get(result,'Unknown net pair error')} at {index[i[0]]} ({names}).")
    if not np.isfinite(curve).all() or not np.isfinite(stats).all(): raise ExecutionBlocked("Nonfinite net pair ledger.")
    entries,exits,resizes,orders,stale,sf,age,ruined=map(int,counts)
    gross,tc,funding,staleamount,peak,turnover=map(float,stats)
    return curve,dict(entries=entries,exits=exits,resizes=resizes,orders=orders,
        stale_mark_pair_hours=float(stale*(pd.Timedelta(frequency)/pd.Timedelta("1h"))),
        gross_price_pnl=gross,trading_cost=tc,funding_paid=funding,turnover=turnover,
        funding_stale_mark_events=sf,funding_missing_candle_mark_events=int(missing.sum()),
        funding_missing_candle_marks_by_symbol={s:int(v) for s,v in zip(symbols,missing) if v},
        funding_stale_mark_max_minutes=float(age*(pd.Timedelta(frequency)/pd.Timedelta("1min"))),
        funding_stale_mark_abs_amount=staleamount,max_observed_gross_to_equity=peak,
        modeled_liquidation=bool(ruined),ending_equity=float(curve[-1]))
