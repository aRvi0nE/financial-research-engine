"""Fixed-grid CSCV PBO and paired studentized Sharpe-difference inference.

These are conditional weight-policy diagnostics, not predictive-signal tests.
References:
Bailey et al., The Probability of Backtest Overfitting (2017).
Ledoit & Wolf, J. Empirical Finance 15 (2008), 850–859.
Politis & White (2004), Patton, Politis & White (2009), automatic bootstrap
block-length selection. This implementation uses a flat-top plug-in selector
on the difference's influence series, instead of Ledoit–Wolf's model-based
coverage calibration.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import math
import json

import numpy as np
import pandas as pd

PBO_BLOCKS=16
PBO_BINS=20
TIE_TOL=1e-10
ALPHA=.05
BOOTSTRAP_DRAWS=4999
BOOTSTRAP_SEED=42
MIN_EFFECTIVE_BLOCKS=8


def _sharpe_from_sums(sums,squares,n,annualization=365.):
    mean=sums/n
    var=np.maximum((squares-n*mean**2)/(n-1),0.)
    return np.divide(np.sqrt(annualization)*mean,np.sqrt(var),
                     out=np.zeros_like(mean),where=var>1e-24)


def pbo_from_stats(stats,days,out, *, annualization=365.):
    """16 chronological blocks, all 8/8 splits. Scores of fixed candidates."""
    out=Path(out)
    s=PBO_BLOCKS
    length,discard=divmod(days,s)
    stats=np.asarray(stats,dtype=float)
    if stats.ndim!=2 or stats.shape[1]!=2*s+2 or len(stats)<2 or length<2:
        raise ValueError("Invalid PBO block statistics.")
    if not np.isfinite(stats).all():
        result=dict(status="NOT_TESTABLE",pbo=None,
                    reason="A candidate has nonfinite returns; cannot rank all candidates.")
        (out/"pbo_summary.json").write_text(json.dumps(result,indent=2)+"\n")
        return result
    sums=stats[:,:2*s:2]; squares=stats[:,1:2*s:2]
    all_sums=sums.sum(axis=1); all_squares=squares.sum(axis=1)
    n=length*(s//2)
    subsets=list(combinations(range(s),s//2))
    masks=np.zeros((len(subsets),s),dtype=float)
    for i,subset in enumerate(subsets):
        masks[i,list(subset)]=1.
    records=[]; histogram=np.zeros(PBO_BINS)
    # Bound memory; each row is one split, each column a weight candidate.
    for a in range(0,len(masks),64):
        m=masks[a:a+64]
        ins=m@sums.T; insq=m@squares.T
        isin=_sharpe_from_sums(ins,insq,n,annualization)
        oos=_sharpe_from_sums(all_sums-ins,all_squares-insq,n,annualization)
        for j,(train,test) in enumerate(zip(isin,oos)):
            best=float(train.max())
            win=np.flatnonzero(np.abs(train-best)<=TIE_TOL)
            ordered=np.sort(test)
            w=test[win]
            lo=np.searchsorted(ordered,w-TIE_TOL,side="left")
            hi=np.searchsorted(ordered,w+TIE_TOL,side="right")
            percentile=(lo+(hi-lo+1.)/2.)/(len(test)+1.)
            failure=float(np.mean(percentile<=.5))
            histogram+=np.bincount(np.minimum(PBO_BINS-1,(percentile*PBO_BINS).astype(int)),
                                   minlength=PBO_BINS)/len(win)
            mask=sum(1<<int(k) for k in subsets[a+j])
            records.append(dict(training_block_mask=mask,training_best_sharpe=best,
                mean_winner_oos_sharpe=float(w.mean()),
                mean_winner_oos_percentile=float(percentile.mean()),
                tied_winners=int(len(win)),failure_fraction=failure))
    frame=pd.DataFrame(records)
    expected=math.comb(s,s//2)
    if len(frame)!=expected or not np.isclose(histogram.sum(),expected):
        raise RuntimeError("Incomplete PBO splits.")
    value=float(frame.failure_fraction.mean())
    edges=np.linspace(0.,1.,PBO_BINS+1)
    hist=pd.DataFrame(dict(left=edges[:-1],right=edges[1:],probability=histogram/expected))
    frame.to_csv(out/"pbo_splits.csv",index=False)
    hist.to_csv(out/"pbo_rank_histogram.csv",index=False)
    result=dict(status="TESTED",pbo=value,pbo_pct=100*value,
        blocks=s,days_per_block=length,initial_days_excluded_from_scoring=discard,
        number_of_splits=expected,number_of_weight_combinations=int(len(stats)),
        liquidated_candidates=int(stats[:,2*s].sum()),ruined_candidates=int(stats[:,2*s+1].sum()),
        note="Conditional fixed-candidate grid diagnostic; not a test of averaged weights. "
             "All candidates retained, including liquidated accounts: realized closing loss "
             "on liquidation day, later zero returns (absorbing zero equity if ruined). "
             "No independent trials or policy rejection threshold.")
    (out/"pbo_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    ax.bar(edges[:-1]*100,hist.probability*100,width=100/PBO_BINS,
           align="edge",color=np.where(edges[1:]<=.5,"#bb5147","#2668b8"),
           edgecolor="white",linewidth=.6)
    ax.axvline(50,color="black",linestyle="--",label="Median")
    ax.set(xlim=(0,100),xlabel="Training winner's rank on the other half (percentile)",
           ylabel="Percentage of selections",title=f"Weight-search PBO: {value:.2%}")
    ax.legend(); ax.grid(axis="y",alpha=.2); fig.tight_layout()
    fig.savefig(out/"pbo_histogram.png",dpi=160); plt.close(fig)
    return result


def _delta_and_influence(x,annualization=365.):
    """x[:,0]=equal, x[:,1]=trained. Sample-SD annualized Sharpe & delta influence."""
    x=np.asarray(x,dtype=float)
    n=len(x)
    mean=x.mean(axis=0)
    z=x-mean
    var=np.mean(z*z,axis=0)
    if (var<=1e-24).any() or not np.isfinite(var).all():
        return None,None
    sd=np.sqrt(var)
    factor=np.sqrt(annualization*(n-1.)/n)
    sr=factor*mean/sd
    # Delta method for mean / standard deviation; centered individual terms.
    psi=factor*(z/sd-(mean/(2.*sd**3))*(z*z-var))
    influence=psi[:,1]-psi[:,0]
    delta=float(sr[1]-sr[0])
    if not np.isfinite(delta) or not np.isfinite(influence).all():
        return None,None
    return delta,influence


def _automatic_block_length(influence):
    """Flat-top autocovariance plug-in, circular-block optimal-length formula.

    Estimate the lag range using the first run of insignificant autocorrelations.
    Then estimate g and the long-run variance with flat-top weights. PPW-style
    selector applied to the influence of the target statistic itself, not
    the raw BTC returns. Fixed before outcomes; no significance search.
    """
    z=np.asarray(influence,dtype=float)
    z=z-z.mean()
    n=len(z)
    k=max(5,int(math.ceil(math.log10(n))))
    maxlag=min(n-1,int(math.ceil(math.sqrt(n)+k)))
    if maxlag<k:
        return None
    gamma=np.array([np.dot(z[:n-l],z[l:])/n for l in range(maxlag+1)])
    if not np.isfinite(gamma).all() or gamma[0]<=1e-24:
        return None
    band=2.*math.sqrt(math.log10(n)/n)
    rho=np.abs(gamma[1:]/gamma[0])
    cutoff=next((i for i in range(len(rho)-k+1)
                 if np.all(rho[i:i+k]<=band)),maxlag)
    m=min(maxlag,2*max(cutoff,1))
    lag=np.arange(1,m+1,dtype=float)
    flat=np.minimum(1.,2.*(1.-lag/m))
    longvar=gamma[0]+2.*np.dot(flat,gamma[1:m+1])
    g=2.*np.dot(flat*lag,gamma[1:m+1])
    if not np.isfinite(longvar) or longvar<=1e-24:
        return None
    raw=((2.*g*g*n)/((4./3.)*longvar**2))**(1./3.)
    if not np.isfinite(raw):
        return None
    # Usual finite-sample cap; gate separately requires enough blocks.
    return max(1,min(int(math.ceil(raw)),int(math.ceil(3.*math.sqrt(n))),n))


def _observed_se(influence,b):
    """Circular overlapping block-sum standard error of the original delta."""
    n=len(influence)
    x=np.r_[influence,influence[:b-1]]
    prefix=np.r_[0.,np.cumsum(x)]
    sums=prefix[b:b+n]-prefix[:n]
    return float(np.sqrt(np.mean(sums*sums)/(b*n)))


def _bootstrap_se(influence,b):
    """New SE per replicate; block sums, including any truncated last block."""
    n=len(influence)
    starts=np.arange(0,n,b)
    sums=np.add.reduceat(influence,starts)
    return float(np.sqrt(np.dot(sums,sums))/n)


def compare_sharpes(equal_equity,trained_equity,has_fitted_comparison, *, annualization=365.):
    """One-sided studentized circular pairs bootstrap of the net Sharpe gap.

    All inputs are finished evaluation days only. Return an explicit
    non-rejection if no prior fitted comparison, common observations,
    variance, or usable blocks. Undefined replicates count against rejection.
    """
    e=np.asarray(equal_equity,dtype=float)
    t=np.asarray(trained_equity,dtype=float)
    n=len(e)
    result=dict(status="NOT_TESTABLE",days=n,alpha=ALPHA,bootstrap_draws=BOOTSTRAP_DRAWS,
                seed=BOOTSTRAP_SEED,block_days=None,valid_draws=0,delta_sharpe=None,
                original_standard_error=None,p_value=None,lower_95_bound=None,
                significant_improvement=False)
    def unavailable(reason):
        return dict(result,reason=reason)
    if n!=len(t) or e.ndim!=1 or t.ndim!=1:
        raise ValueError("Paired equity series must align.")
    if not has_fitted_comparison or n<2:
        return unavailable("No completed fitted-weight comparison.")
    if (not np.isfinite(e).all() or not np.isfinite(t).all() or (e<=0).any() or (t<=0).any()):
        return unavailable("A path is ruined or nonfinite.")
    x=np.column_stack([e/np.r_[1.,e[:-1]]-1.,t/np.r_[1.,t[:-1]]-1.])
    if np.array_equal(x[:,0],x[:,1]):
        result.update(status="NO_DIFFERENCE",delta_sharpe=0.,p_value=1.)
        return result
    delta,psi=_delta_and_influence(x,annualization)
    if delta is None:
        return unavailable("A return series has zero variance.")
    result["delta_sharpe"]=delta
    b=_automatic_block_length(psi)
    result["block_days"]=b
    if b is None or n//b<MIN_EFFECTIVE_BLOCKS:
        return unavailable("Too few effective blocks or undefined block length.")
    se=_observed_se(psi,b)
    if not np.isfinite(se) or se<=1e-12:
        return unavailable("Undefined uncertainty of the observed difference.")
    result["original_standard_error"]=se
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    m=math.ceil(n/b)
    offsets=np.arange(b)
    draws=np.full(BOOTSTRAP_DRAWS,np.inf)
    for j in range(BOOTSTRAP_DRAWS):
        starts=rng.integers(0,n,size=m)
        ix=((starts[:,None]+offsets)%n).ravel()[:n]
        d,p=_delta_and_influence(x[ix],annualization)
        if d is None:
            continue
        s=_bootstrap_se(p,b)
        if np.isfinite(s) and s>1e-12:
            statistic=(d-delta)/s
            if np.isfinite(statistic):
                draws[j]=statistic
    valid=int(np.isfinite(draws).sum())
    # Undefined draws count against evidence, not silently discarded.
    p=float((1+np.count_nonzero(draws>=delta/se))/(BOOTSTRAP_DRAWS+1))
    # Match the empirical one-sided tail to a conservative order statistic.
    rank=min(BOOTSTRAP_DRAWS-1,math.ceil((1.-ALPHA)*(BOOTSTRAP_DRAWS+1))-1)
    quant=float(np.sort(draws)[rank])
    lower=delta-quant*se if np.isfinite(quant) else None
    result.update(status="TESTED",valid_draws=valid,p_value=p,lower_95_bound=lower,
                  significant_improvement=bool(delta>0. and p<ALPHA and lower is not None and lower>0.))
    return result
