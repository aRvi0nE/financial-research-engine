"""Same max-statistic bootstrap, generalized to continuous forecast values.

For +/-1 signals, the fitted return difference between +1 and -1 equals
the original bullish minus bearish conditional mean exactly. Delegate to the
legacy binary test to preserve its numerical implementation. For continuous
scores use 2 times the regression slope, and the same centered influence,
daily aggregation, block length, random draws, and maximum null statistic.
"""
import numpy as np
import pandas as pd

from research import predictive_power as binary_test
from . import protocol as p


def complete_events(prices,X):
    t=pd.DatetimeIndex(prices.timestamp).as_unit("ns")
    e=pd.DatetimeIndex(X.index).as_unit("ns")
    if (t.get_indexer(e)<0).any():
        raise RuntimeError("Event absent from original prices.")
    ends=np.column_stack([t.get_indexer(e+pd.Timedelta(days=h)) for h in p.HORIZONS])
    return X.iloc[np.flatnonzero((ends>=0).all(axis=1))]


def _continuous_test(prices,X,*,horizons,n_boot,random_state,pairs=None):
    t=pd.DatetimeIndex(prices.timestamp).as_unit("ns")
    e=pd.DatetimeIndex(X.index).as_unit("ns")
    close=prices.close.to_numpy(dtype=float)
    starts=t.get_indexer(e)
    ends=np.column_stack([t.get_indexer(e+pd.Timedelta(days=h)) for h in horizons])
    if (starts<0).any() or (ends<0).any():
        raise ValueError("Require complete events before running test.")
    Y=close[ends]/close[starts,None]-1
    x=X.to_numpy(dtype=float)
    n,m=x.shape
    xc=x-x.mean(axis=0)
    var=(xc*xc).mean(axis=0)
    if (var<=0).any():
        raise ValueError("Constant forecast entered predictive test.")
    yc=Y-Y.mean(axis=0)
    if pairs is None:
        col_ids=np.repeat(np.arange(m),len(horizons))
        horizon_ids=np.tile(np.arange(len(horizons)),m)
    else:
        col_ids,horizon_ids=map(lambda z:np.asarray(z,dtype=int),zip(*pairs))
    # One column per planned comparison, never cross-match unrequested pairs.
    z=xc[:,col_ids]
    y=yc[:,horizon_ids]
    v=var[col_ids]
    beta=(z*y).mean(axis=0)/v
    effect=2*beta
    score=2*z*(y-z*beta[None,:])/v[None,:]
    days=(e.normalize()-e[0].normalize()).days.to_numpy()
    nd=int(days.max())+1
    block=2*max(horizons)
    if nd<2*block:
        raise ValueError("Insufficient history for block bootstrap.")
    daily=np.zeros((nd,score.shape[1]))
    np.add.at(daily,days,score)
    daily-=daily.mean(axis=0)
    doubled=np.concatenate([daily,daily],axis=0)
    prefix=np.vstack([np.zeros(daily.shape[1]),np.cumsum(doubled,axis=0)])
    lengths=np.full(int(np.ceil(nd/block)),block,dtype=int)
    lengths[-1]=nd-block*(len(lengths)-1)
    rng=np.random.default_rng(random_state)
    boot=np.empty((n_boot,daily.shape[1]))
    for i in range(n_boot):
        pos=rng.integers(0,nd,size=len(lengths))
        boot[i]=(prefix[pos+lengths]-prefix[pos]).sum(axis=0)/n
    se=boot.std(axis=0,ddof=1)
    if (~np.isfinite(se)).any() or (se<=0).any():
        raise ValueError("Degenerate bootstrap variance.")
    observed=effect.ravel()/se
    null_max=(boot/se).max(axis=1)
    adjusted=(1+(null_max[:,None]>=observed[None,:]).sum(axis=0))/(n_boot+1)
    result=pd.DataFrame({
        "representation":X.columns.get_level_values(0).to_numpy()[col_ids],
        "parameter":X.columns.get_level_values(1).to_numpy()[col_ids],
        "return_horizon_days":np.asarray(horizons)[horizon_ids],
        "effect_pct":100*effect.ravel(),"adjusted_p":adjusted,
    })
    result.attrs.update(observations=n,comparisons=len(result),
                        family_p=float((1+(null_max>=observed.max()).sum())/(n_boot+1)))
    return result,e


def planned_horizons(param):
    return p.HORIZONS if param["horizon"] is None else (param["horizon"],)


def test(prices,X,bank=None):
    a=X.to_numpy(dtype=float)
    if not np.isfinite(a).all() or (np.abs(a)>1).any():
        raise ValueError("Forecast matrix must contain finite values in [-1,1].")
    matched=bank is not None and any(bank[cid]["horizon"] is not None for _,cid in X.columns)
    if matched:
        pairs=[(i,p.HORIZONS.index(h)) for i,(_,cid) in enumerate(X.columns)
               for h in planned_horizons(bank[cid])]
        return _continuous_test(prices,X,horizons=p.HORIZONS,n_boot=p.N_BOOT,
                                random_state=p.RANDOM_STATE,pairs=pairs)
    if np.isin(a,[-1,1]).all():
        result,events=binary_test.run_test(
            prices,X,horizons=p.HORIZONS,n_boot=p.N_BOOT,
            random_state=p.RANDOM_STATE,return_events=True)
        result=result.rename(columns={"lookback":"parameter","difference_pct":"effect_pct"})
        return result,events
    return _continuous_test(prices,X,horizons=p.HORIZONS,n_boot=p.N_BOOT,random_state=p.RANDOM_STATE)
