"""Fit weights from daily net returns of separately executed, flat-at-close sleeves.

Uses the existing research weight grid, window length, CSCV PBO and paired
Sharpe significance test without pretending distinct stop fills net at one
common close. The portfolio is reallocated to its weights once per day.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .weighting import _grid, WINDOW_DAYS
from .weight_validation import pbo_from_stats, PBO_BLOCKS, TIE_TOL, compare_sharpes


def static_returns(returns,weights):
    """Fixed allocation at phase start; no unpaid rebalancing of open legs."""
    x=np.asarray(returns,float)
    equity=np.vstack([np.ones(x.shape[1]),np.cumprod(1+x,axis=0)])@np.asarray(weights,float).T
    return np.divide(equity[1:],equity[:-1],out=np.ones_like(equity[1:]),where=equity[:-1]>0)-1

def fit_weights(returns,out, *, annualization=365., static=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    n=returns.shape[1]; nd=len(returns)
    equal=np.full(n,1./n) if n else np.empty(0)
    def finish(w,status,pbo=None,**kw):
        report=dict(status=status,weights=w.tolist(),training_days=nd,
                    pbo=pbo or dict(status="NOT_TESTABLE",pbo=None,reason=status),**kw)
        if static: report["capital_policy"]="fixed sleeve allocations; no daily rebalancing"
        (out/"weights.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        return w,report
    if n<2:
        return finish(equal,"FEWER_THAN_TWO_SIGNALS")
    if nd<WINDOW_DAYS or nd//PBO_BLOCKS<2:
        return finish(equal,"INSUFFICIENT_TRAINING_DAYS")
    grid,divisions=_grid(n)
    if grid is None:
        return finish(equal,"GRID_CAP_EXCEEDED")
    x=returns.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x<-1-1e-12).any():
        raise ValueError("Invalid daily sleeve returns.")
    r=static_returns(x,grid) if static else x@grid.T
    ruined=(r<=-1+1e-12)
    # A fully ruined portfolio remains ruined on all subsequent days.
    prior=np.vstack([np.zeros((1,len(grid)),dtype=bool),
                     np.maximum.accumulate(ruined,axis=0)[:-1]])
    r[ruined]=-1.
    r[prior]=0.
    prefix=np.vstack([np.zeros(len(grid)),r.cumsum(axis=0)])
    squares=np.vstack([np.zeros(len(grid)),np.square(r).cumsum(axis=0)])
    length,discard=divmod(nd,PBO_BLOCKS)
    stats=np.zeros((len(grid),2*PBO_BLOCKS+2))
    for j in range(PBO_BLOCKS):
        a=discard+j*length; b=a+length
        stats[:,2*j]=prefix[b]-prefix[a]
        stats[:,2*j+1]=squares[b]-squares[a]
    # Sleeve-level liquidations are recorded in trade ledgers; these columns
    # refer to whole portfolios, which are unlevered daily allocations.
    stats[:,-1]=ruined.any(axis=0)
    pbo=pbo_from_stats(stats,nd,out,annualization=annualization)
    # Same rolling windows as the prior research weighting process.
    rows=[]; winners=[]
    for a in range(nd-WINDOW_DAYS+1):
        b=a+WINDOW_DAYS
        if static:
            # Reinitialize allocations for each 234-day weight-scoring window.
            # Underlying sleeve trades remain their causal modeled paths.
            rr=static_returns(x[a:b],grid)
            total=rr.sum(axis=0); sq=np.square(rr).sum(axis=0)
        else:
            total=prefix[b]-prefix[a]
            sq=squares[b]-squares[a]
        v=np.maximum((sq-total*total/WINDOW_DAYS)/(WINDOW_DAYS-1),0.)
        scores=np.divide(np.sqrt(annualization)*total/WINDOW_DAYS,np.sqrt(v),
                         out=np.zeros_like(total),where=v>1e-24)
        if not (v>1e-24).any():
            continue
        top=np.max(scores)
        tied=np.flatnonzero(np.abs(scores-top)<=TIE_TOL)
        w=grid[tied].mean(axis=0)
        winners.append(w)
        rows.append(dict(start=str(returns.index[a]),end=str(returns.index[b-1]),
                         tied_grid_points=len(tied),sharpe=float(top),
                         **{f"weight_{i+1}":float(x) for i,x in enumerate(w)}))
    pd.DataFrame(rows).to_csv(out/"weight_windows.csv",index=False)
    if not winners:
        return finish(equal,"NO_VALID_WEIGHT_WINDOWS",pbo=pbo)
    w=np.mean(winners,axis=0); w/=w.sum()
    return finish(w,"TRAINED",pbo=pbo,grid_combinations=len(grid),
                  grid_divisions=divisions,valid_windows=len(winners))
