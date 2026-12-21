"""Common maxT family over explicit planned comparison keys.

Persistent forecasts use the historical mean difference (binary) or twice
OLS slope (continuous); sparse forecasts preserve neutral/NaN semantics.
All hypotheses in a phase share the same circular block draws. Batches
only bound memory; maxima are combined before any selection.
"""
import numpy as np
import pandas as pd

KEYS=["representation","candidate_id","future_window","contrast"]

def test_family(panels, targets, plan, protocol, *, sparse=False):
    """Return one row per planned comparison, even if untestable."""
    for r,X in panels.items():
        if r not in targets or not X.index.equals(targets[r].index) or X.index.has_duplicates or not X.index.is_monotonic_increasing:
            raise ValueError("Forecast and target observation indices must align exactly.")
    rows=[]; work=[]
    shift=pd.Timedelta(nanoseconds=1 if protocol.clock.market else 0)
    indices=[p.index for p in panels.values() if len(p)]
    first=min((ix[0]-shift).normalize() for ix in indices) if indices else None
    last=max((ix[-1]-shift).normalize() for ix in indices) if indices else None
    nd=0 if first is None else int((last-first)/pd.Timedelta("1d"))+1
    for r,c,h in plan:
        for contrast in protocol.contrasts:
            row=dict(representation=r,candidate_id=c,future_window=h,contrast=contrast,status="NOT_TESTABLE",
                     reason="Unavailable forecast/target",observations=0,bullish_count=0,bearish_count=0,
                     bullish_mean_pct=np.nan,bearish_mean_pct=np.nan,effect_pct=np.nan,
                     statistic=np.nan,adjusted_p=np.nan,significant_positive=False)
            k=len(rows); rows.append(row)
            if r not in panels or c not in panels[r] or h not in targets[r] or nd<2*protocol.block_days:
                if nd<2*protocol.block_days: row["reason"]="Insufficient block history"
                continue
            x=panels[r][c].to_numpy(float); y=targets[r][h].to_numpy(float)
            ok=np.isfinite(x)&np.isfinite(y)
            x=x[ok]; y=y[ok]
            days=((panels[r].index[ok]-shift).normalize()-first).days.to_numpy(dtype=int)
            if not len(x): continue
            up=x==1; dn=x==-1
            nu=int(up.sum()); ndn=int(dn.sum())
            row.update(observations=len(x),bullish_count=nu,bearish_count=ndn,
                       bullish_mean_pct=100*y[up].mean() if nu else np.nan,
                       bearish_mean_pct=100*y[dn].mean() if ndn else np.nan)
            if contrast!="directional":
                if not np.isin(x,[-1,0,1]).all():
                    raise ValueError("Separate directional legs require discrete forecast states.")
                mask,sgn=(up,1) if contrast=="bullish_vs_zero" else (dn,-1)
                if mask.sum()<2: row["reason"]="Too few leg observations"; continue
                z=sgn*y[mask]; effect=z.mean()
                contrib=np.bincount(days[mask],weights=(z-effect)/len(z),minlength=nd)
            elif sparse or np.isin(x,[-1,1]).all():
                if sparse and not np.isin(x,[-1,0,1]).all(): raise ValueError("Sparse signals must be ternary.")
                if min(nu,ndn)<(2 if sparse else 1):
                    row["reason"]="Too few directional observations"; continue
                mu=y[up].mean(); md=y[dn].mean(); effect=mu-md
                contrib=np.bincount(days[up],weights=(y[up]-mu)/nu,minlength=nd)-np.bincount(days[dn],weights=(y[dn]-md)/ndn,minlength=nd)
            else:
                z=x-x.mean(); yy=y-y.mean(); v=np.mean(z*z)
                if v<=0: row["reason"]="Constant forecast"; continue
                beta=np.mean(z*yy)/v; effect=2*beta
                contrib=np.bincount(days,weights=2*z*(yy-beta*z)/v/len(z),minlength=nd)
            row.update(effect_pct=float(100*effect),reason="Pending bootstrap",status="PENDING")
            work.append((k,contrib))
    if not rows:
        return pd.DataFrame(columns=KEYS+["status","reason","effect_pct","adjusted_p","significant_positive"])
    result=pd.DataFrame(rows)
    maximum=np.full(protocol.n_boot,-np.inf)
    for a in range(0,len(work),protocol.batch_size):
        batch=work[a:a+protocol.batch_size]
        daily=np.column_stack([z for _,z in batch])
        daily-=daily.mean(axis=0)
        prefix=np.vstack([np.zeros((1,len(batch))),np.cumsum(np.vstack([daily,daily]),axis=0)])
        sizes=np.full(int(np.ceil(nd/protocol.block_days)),protocol.block_days,dtype=int)
        sizes[-1]=nd-(len(sizes)-1)*protocol.block_days
        rng=np.random.default_rng(protocol.seed)
        boot=np.empty((protocol.n_boot,len(batch)))
        for j in range(len(boot)):
            loc=rng.integers(0,nd,len(sizes))
            boot[j]=(prefix[loc+sizes]-prefix[loc]).sum(axis=0)
        se=boot.std(axis=0,ddof=1); valid=np.isfinite(se)&(se>0)
        ids=np.asarray([k for k,_ in batch])
        result.loc[ids[~valid],"status"]="NOT_TESTABLE"
        result.loc[ids[~valid],"reason"]="Degenerate bootstrap variance"
        if valid.any():
            use=ids[valid]; null=boot[:,valid]/se[valid]
            observed=result.loc[use,"effect_pct"].to_numpy()/100/se[valid]
            maximum=np.maximum(maximum,(np.abs(null) if protocol.alternative=="two-sided" else null).max(axis=1))
            result.loc[use,"statistic"]=observed
            result.loc[use,"status"]="TESTED"
            result.loc[use,"reason"]=""
    ok=result.status.eq("TESTED")
    family_p=None
    if ok.any():
        obs=result.loc[ok,"statistic"].to_numpy()
        compare=np.abs(obs) if protocol.alternative=="two-sided" else obs
        p=(1+len(maximum)-np.searchsorted(np.sort(maximum),compare,side="left"))/(len(maximum)+1)
        result.loc[ok,"adjusted_p"]=p
        result.loc[ok,"significant_positive"]=(obs>0)&(p<protocol.alpha)
        family_p=float((1+np.count_nonzero(maximum>=compare.max()))/(len(maximum)+1))
    result.attrs.update(family_p=family_p,tested_comparisons=int(ok.sum()),planned_comparisons=len(result),calendar_days=nd)
    return result
