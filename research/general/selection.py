"""Automatic plateau selection and correlation filtering, independent of formula."""
import numpy as np
import pandas as pd
from . import protocol as p


def identify_plateaus(results,spec,bank):
    rows=[]
    for r in spec.frequencies:
        for h in p.HORIZONS:
            subset=results.loc[(results.representation==r)
                               & (results.return_horizon_days==h)]
            eligibility=(subset.adjusted_p<p.ALPHA)&(subset.effect_pct>0)
            if "eligible" in subset:
                eligibility &= subset.eligible
            passing=set(subset.loc[eligibility,"parameter"])
            for i,sw in enumerate(spec.sweeps):
                ids=[f"{i}:{j}" for j in range(len(sw.values))]
                run=[]
                for cid in (*ids,None):
                    if cid in passing:
                        run.append(cid)
                        continue
                    if len(run)>=p.MIN_PLATEAU:
                        a,b=bank[run[0]]["coordinate"],bank[run[-1]]["coordinate"]
                        mid=(a+b)/2
                        chosen=min(run,key=lambda v:(abs(bank[v]["coordinate"]-mid),
                                                       -bank[v]["coordinate"]))
                        rows.append(dict(
                            representation=r,return_horizon_days=int(h),sweep=sw.name,
                            first_parameter=bank[run[0]]["label"],
                            last_parameter=bank[run[-1]]["label"],
                            significant_grid_points=len(run),midpoint_coordinate=mid,
                            selected_parameter=bank[chosen]["label"],candidate_id=chosen))
                    run=[]
    return rows


def cluster(plateaus,X,bank,frequencies):
    key=lambda c:(frequencies.index(c[0]),bank[c[1]]["sweep_index"],bank[c[1]]["index"])
    candidates=sorted({(x["representation"],x["candidate_id"]) for x in plateaus},key=key)
    if not candidates:
        return [],[],pd.DataFrame()
    selected=X.loc[:,candidates].to_numpy(dtype=float)
    if (selected.std(axis=0)==0).any():
        raise RuntimeError("Constant plateau representative.")
    corr=np.atleast_2d(np.corrcoef(selected,rowvar=False))
    if corr.shape!=(len(candidates),len(candidates)) or not np.isfinite(corr).all():
        raise RuntimeError("Undefined forecast correlation.")
    abs_corr=np.clip(np.abs(corr),0,1)
    groups=[(i,) for i in range(len(candidates))]
    while True:
        best=None
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                value=float(abs_corr[np.ix_(groups[i],groups[j])].min())
                if value<p.CORRELATION:
                    continue
                rank=(-value,groups[i],groups[j])
                if best is None or rank<best[0]:
                    best=(rank,i,j)
        if best is None:
            break
        _,i,j=best
        merged=tuple(sorted(groups[i]+groups[j]))
        groups=sorted([g for k,g in enumerate(groups) if k not in (i,j)]+[merged])
    reps=[]
    membership=[]
    for group,g in enumerate(groups,1):
        representative=min(g,key=lambda i:(-float(abs_corr[i,list(g)].mean()),i))
        reps.append(candidates[representative])
        for i in g:
            r,cid=candidates[i]
            membership.append(dict(group=group,representation=r,candidate_id=cid,
                                   sweep=bank[cid]["sweep"],parameter=bank[cid]["label"],
                                   representative=i==representative))
    names=[f"{r}/{bank[cid]['sweep']}/{bank[cid]['label']}" for r,cid in candidates]
    return reps,membership,pd.DataFrame(corr,index=names,columns=names)
