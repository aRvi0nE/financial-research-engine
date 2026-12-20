"""Generic predictive screen for timestamped directional forecasts.

Observation schedules, parameter axes, future windows and block length are
inputs. No trading logic, particular indicator or calendar session is assumed.
The existing persistent-forecast execution pipeline is not replaced.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from research.data import load_data
from .forecast_validation import correlation_filter


@dataclass(frozen=True)
class StudySpec:
    name: str
    representations: tuple[str, ...]
    axes: dict[str, tuple[float, ...]]
    return_windows: tuple[str, ...]
    block_days: int
    # Provider: (minute, representation, ordered parameters) -> SignalPanel.
    observe: object
    n_boot: int = 4999
    seed: int = 42
    alpha: float = .05
    min_plateau: int = 3
    correlation_threshold: float = .8
    min_direction_observations: int = 2

    def __post_init__(self):
        if not self.name or not callable(self.observe) or not self.representations:
            raise ValueError("Provide a study name and observation provider.")
        if len(set(self.representations)) != len(self.representations):
            raise ValueError("Representations must be unique.")
        if not self.axes or any(len(v)<self.min_plateau or
            not np.isfinite(v).all() or any(b<=a for a,b in zip(v,v[1:]))
            for v in self.axes.values()):
            raise ValueError("Each axis must contain ordered distinct numeric grid values.")
        durations = [pd.Timedelta(w) for w in self.return_windows]
        if (not durations or len(set(durations))!=len(durations)
                or any(pd.isna(w) or w<=pd.Timedelta(0) for w in durations)):
            raise ValueError("Return windows must be distinct positive durations.")
        if self.block_days<1 or self.n_boot<99 or not 0<self.alpha<1:
            raise ValueError("Invalid bootstrap settings.")
        if self.min_plateau<2 or self.min_direction_observations<2:
            raise ValueError("Invalid minimum observations/plateau size.")


@dataclass
class SignalPanel:
    # Rows are actual observation timestamps; columns are ordered candidate IDs.
    # +/-1 = direction, 0 = observed neutral, NaN = unavailable.
    signals: pd.DataFrame
    # Optional latest allowed target endpoint for each row (inclusive).
    target_deadline: pd.DatetimeIndex | None = None


def load_training(source, *, cutoff=None, timestamp_unit=None, fields=("close",)):
    """Read only the recorded training file, or explicitly cut a raw file."""
    source = Path(source)
    if source.is_dir():
        info = json.loads((source/"summary.json").read_text())["training"]
        boundary = pd.to_datetime(info["exclusive_cutoff"],utc=True)
        if cutoff is not None and pd.to_datetime(cutoff,utc=True)!=boundary:
            raise ValueError("Cutoff differs from the original split.")
        file = source/"train.csv"
    else:
        info = None
        if cutoff is None:
            raise ValueError("For a raw CSV, supply the original exclusive cutoff.")
        boundary = pd.to_datetime(cutoff,utc=True)
        file = source
    wanted = set(fields)|{"timestamp","open_time_us"}
    raw = pd.read_csv(file,usecols=lambda c:c in wanted)
    if not set(fields)<=set(raw.columns):
        raise ValueError(f"{file.name} lacks {set(fields)-set(raw.columns)}. "
                         "Use the original minute CSV and original --cutoff.")
    frame = load_data(raw,timestamp_unit=timestamp_unit)
    del raw
    if info is not None:
        if (len(frame)!=int(info["rows"]) or
            frame.timestamp.iloc[0]!=pd.to_datetime(info["start"],utc=True) or
            frame.timestamp.iloc[-1]!=pd.to_datetime(info["end"],utc=True) or
            (frame.timestamp>=boundary).any()):
            raise ValueError("Saved training data differ from original summary.")
    else:
        frame = frame.loc[frame.timestamp<boundary].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No training data before boundary.")
    index = pd.DatetimeIndex(frame.timestamp,name="timestamp").as_unit("ns")
    if not index.equals(index.floor("min")):
        raise ValueError("Expected completed minute timestamps.")
    data = frame[list(fields)].apply(pd.to_numeric,errors="raise").astype(float)
    data.index = index
    if not np.isfinite(data.to_numpy()).all() or (data<=0).any().any():
        raise ValueError("Observed prices must be finite and positive.")
    return data,boundary


def complete_time_bars(minute,frequency):
    """Fixed UTC time bars, indexed by availability; retain missing slots."""
    step = pd.Timedelta(frequency)
    n = int(step/pd.Timedelta("1min"))
    if n<1 or step!=pd.Timedelta(minutes=n):
        raise ValueError("Need a positive whole number of source minutes.")
    if n==1:
        return minute.reindex(pd.date_range(minute.index[0],minute.index[-1],freq="1min"))
    aggregations = {"open":"first","high":"max","low":"min","close":"last"}
    cols = {k:v for k,v in aggregations.items() if k in minute}
    groups = minute.resample(f"{n}min",closed="right",label="right")
    bars = groups.agg(cols)
    complete = groups[list(cols)].count().eq(n).all(axis=1)
    bars.loc[~complete,:] = np.nan
    return bars.loc[bars.index<=minute.index[-1]]


def _index(index):
    index = pd.DatetimeIndex(index)
    if index.tz is None or index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Use chronological, unique, timezone-aware observations.")
    return index.tz_convert("UTC").as_unit("ns")


def forward_returns(close, observations, windows, deadline=None):
    """Exact completed-price endpoints. Missing/late targets remain NaN."""
    times = _index(close.index)
    events = _index(observations)
    a = times.get_indexer(events)
    if (a<0).any():
        raise ValueError("Observation timestamp absent from the source prices.")
    prices = close.to_numpy(dtype=float)
    out = np.full((len(events),len(windows)),np.nan)
    if deadline is not None:
        d = pd.DatetimeIndex(deadline)
        if len(d)!=len(events) or d.tz is None:
            raise ValueError("Expected one timezone-aware target deadline per observation.")
        d = d.tz_convert("UTC")
    for j,w in enumerate(windows):
        target = events+pd.Timedelta(w)
        b = times.get_indexer(target)
        ok = b>=0
        if deadline is not None:
            ok &= (target<=d)
        out[ok,j] = prices[b[ok]]/prices[a[ok]]-1.
    return pd.DataFrame(out,index=events,columns=list(windows))


def directional_tests(panels, targets, *, block_days, n_boot, seed, alpha,
                      min_direction_observations=2, calendar_bounds=None,
                      return_null_max=False):
    """Difference of conditional means; joint centered max-statistic.

    Each panel can have its own observation clock; each target may have
    missing outcomes (e.g. end beyond a session boundary). Zero forecasts
    are neutral, not bearish. NaN forecasts are unavailable.

    For each hypothesis aggregate (return - conditional mean)/direction count
    with the appropriate sign by UTC day. Resample the SAME day blocks for
    every hypothesis, including days with no signals. This is the original
    first-order centered mean-difference bootstrap, extended to sparse
    signals and different eligible observation sets.
    """
    if set(panels)!=set(targets) or not panels:
        raise ValueError("Supply matching predictor and target panels.")
    if any(not len(p.signals) for p in panels.values()):
        raise ValueError("An observation panel is empty.")
    first=min(_index(p.signals.index)[0].normalize() for p in panels.values())
    last=max(_index(p.signals.index)[-1].normalize() for p in panels.values())
    # Optional fixed calendar and null-max output allow memory-bounded
    # batches to share EXACTLY the same circular block draws. Default
    # behavior, including the calendar, remains unchanged for old callers.
    if calendar_bounds is not None:
        bound_first,bound_last=(pd.to_datetime(v,utc=True).normalize()
                                for v in calendar_bounds)
        if bound_first>first or bound_last<last or bound_first>bound_last:
            raise ValueError("Fixed calendar must contain all observations.")
        first,last=bound_first,bound_last
    nd=int((last-first)/pd.Timedelta("1d"))+1
    if nd<2*block_days:
        raise ValueError("Insufficient calendar history for block length.")
    n_tests=sum(len(p.signals.columns)*len(targets[r].columns) for r,p in panels.items())
    daily = np.zeros((nd,n_tests),dtype=float)
    rows=[]
    for rep,panel in panels.items():
        X=panel.signals
        Y=targets[rep]
        if not X.index.equals(Y.index) or not X.columns.is_unique or not Y.columns.is_unique:
            raise ValueError("Predictor and target panels must align.")
        days=(_index(X.index).normalize()-first).days.to_numpy(dtype=int)
        x=X.to_numpy()
        if not (np.isnan(x)|np.isin(x,[-1,0,1])).all():
            raise ValueError("Directional forecasts must be -1, 0, +1 or unavailable.")
        for h in Y.columns:
            y=Y[h].to_numpy(dtype=float)
            valid=np.isfinite(y)
            for i,cid in enumerate(X.columns):
                s=x[:,i]
                up=valid&(s==1)
                dn=valid&(s==-1)
                nup=int(up.sum()); ndn=int(dn.sum())
                row=dict(representation=rep,candidate_id=cid,future_window=h,
                         eligible_observations=int((valid&np.isfinite(s)).sum()),
                         bullish_count=nup,bearish_count=ndn,
                         bullish_days=int(np.unique(days[up]).size),
                         bearish_days=int(np.unique(days[dn]).size),
                         bullish_mean_pct=float(100*y[up].mean()) if nup else np.nan,
                         bearish_mean_pct=float(100*y[dn].mean()) if ndn else np.nan,
                         effect_pct=np.nan,status="NOT_TESTABLE",
                         reason="Too few observations in one direction.")
                k=len(rows)
                rows.append(row)
                if min(nup,ndn)<min_direction_observations:
                    continue
                a=y[up]; b=y[dn]
                mu=a.mean(); md=b.mean()
                daily[:,k]=(np.bincount(days[up],weights=(a-mu)/nup,minlength=nd)
                            -np.bincount(days[dn],weights=(b-md)/ndn,minlength=nd))
                row.update(effect_pct=float(100*(mu-md)),status="PENDING",reason="")
    result=pd.DataFrame(rows)
    for c in ("standard_error_pct","statistic","adjusted_p"):
        result[c]=np.nan
    result["significant_positive"]=False
    valid=np.flatnonzero(result.status.eq("PENDING").to_numpy())
    family_p=None
    null_max=None
    if len(valid):
        z=daily[:,valid]
        z-=z.mean(axis=0)
        prefix=np.vstack([np.zeros((1,len(valid))),np.cumsum(np.vstack([z,z]),axis=0)])
        sizes=np.full(math.ceil(nd/block_days),block_days,dtype=int)
        sizes[-1]=nd-(len(sizes)-1)*block_days
        rng=np.random.default_rng(seed)
        boot=np.empty((n_boot,len(valid)))
        for i in range(n_boot):
            locations=rng.integers(0,nd,len(sizes))
            boot[i]=(prefix[locations+sizes]-prefix[locations]).sum(axis=0)
        se=boot.std(ddof=1,axis=0)
        ok=np.isfinite(se)&(se>0)
        result.loc[valid[~ok],"status"]="NOT_TESTABLE"
        result.loc[valid[~ok],"reason"]="Degenerate bootstrap variance."
        if ok.any():
            use=valid[ok]; se=se[ok]
            observed=result.loc[use,"effect_pct"].to_numpy()/100/se
            null_max=(boot[:,ok]/se).max(axis=1)
            ordered=np.sort(null_max)
            pv=(1+n_boot-np.searchsorted(ordered,observed,side="left"))/(n_boot+1)
            result.loc[use,"standard_error_pct"]=100*se
            result.loc[use,"statistic"]=observed
            result.loc[use,"adjusted_p"]=pv
            result.loc[use,"status"]="TESTED"
            result.loc[use,"significant_positive"]=(observed>0)&(pv<alpha)
            family_p=float((1+np.count_nonzero(null_max>=observed.max()))/(n_boot+1))
    result.attrs.update(calendar_days=nd,block_days=block_days,planned_comparisons=n_tests,
                        tested_comparisons=int(result.status.eq("TESTED").sum()),family_p=family_p)
    if return_null_max:
        result.attrs["null_max"]=null_max
    return result


def maximal_boxes(mask,min_points=3):
    """All inclusion-maximal fully passing N-dimensional contiguous boxes."""
    mask=np.asarray(mask,dtype=bool)
    if mask.ndim<1 or min_points<2:
        raise ValueError("Invalid plateau grid.")
    ranges=[[(a,b) for a in range(n-min_points+1)
                    for b in range(a+min_points-1,n)] for n in mask.shape]
    passing=[]
    for box in product(*ranges):
        if mask[tuple(slice(a,b+1) for a,b in box)].all():
            passing.append(box)
    # Discard proper sub-boxes without optimizing any test statistic.
    return [a for a in passing if not any(b!=a and all(
        q0<=p0 and q1>=p1 for (p0,p1),(q0,q1) in zip(a,b)) for b in passing)]


def grid_selection(results,spec,configs):
    axes=list(spec.axes)
    shape=tuple(len(v) for v in spec.axes.values())
    ids=np.asarray(list(configs),dtype=object).reshape(shape)
    rows=[]
    for r in spec.representations:
        for h in spec.return_windows:
            passed=results.loc[(results.representation==r)&
                               (results.future_window==h)&
                               results.significant_positive,"candidate_id"]
            mask=np.isin(ids,list(passed))
            for box in maximal_boxes(mask,spec.min_plateau):
                row=dict(representation=r,future_window=h,
                         passing_grid_points=int(np.prod([b-a+1 for a,b in box])))
                indices=[]
                for name,(a,b) in zip(axes,box):
                    values=spec.axes[name]
                    mid=(values[a]+values[b])/2
                    i=min(range(a,b+1),key=lambda j:(abs(values[j]-mid),-values[j]))
                    indices.append(i)
                    row.update({name+"_first":values[a],name+"_last":values[b],
                                name+"_selected":values[i]})
                row["candidate_id"]=str(ids[tuple(indices)])
                rows.append(row)
    columns=["representation","future_window","passing_grid_points"]+[
             a+s for a in axes for s in ("_first","_last","_selected")]+["candidate_id"]
    return pd.DataFrame(rows,columns=columns)


def redundancy_filter(plateaus,panels,threshold):
    """Compare only shared actual observation timestamps, not stale signals."""
    columns=["representation","candidate_id","indicator","group","representative",
             "correlation_status","supported_windows"]
    if plateaus.empty:
        return pd.DataFrame(columns=columns),pd.DataFrame()
    keys=sorted(set(zip(plateaus.representation,plateaus.candidate_id)))
    series=[]; metadata={}
    for r,cid in keys:
        name=f"{r}|{cid}"
        series.append(panels[r].signals[cid].rename(name))
        metadata[name]=(r,cid)
    X=pd.concat(series,axis=1,join="inner").dropna()
    # Sparse signals may be constant on the intersection. Do not silently
    # discard them or invent correlations. Keep as ungrouped representatives.
    variable=[c for c in X if len(X)>=3 and X[c].nunique()>1]
    if variable:
        _,members,corr=correlation_filter(X[variable],threshold)
        members["correlation_status"]="TESTED"
    else:
        members=pd.DataFrame(columns=["indicator","group","representative","correlation_status"])
        corr=pd.DataFrame()
    group=int(members.group.max()) if len(members) else 0
    extra=[]
    for c in X:
        if c not in variable:
            group+=1
            extra.append(dict(indicator=c,group=group,representative=True,
                              correlation_status="UNTESTABLE_RETAINED"))
    if extra:
        members=pd.concat([members,pd.DataFrame(extra)],ignore_index=True)
    if len(members):
        members["representation"]=[metadata[c][0] for c in members.indicator]
        members["candidate_id"]=[metadata[c][1] for c in members.indicator]
        members["supported_windows"]=[";".join(dict.fromkeys(
            plateaus.loc[(plateaus.representation==r)&(plateaus.candidate_id==c),"future_window"]))
            for r,c in zip(members.representation,members.candidate_id)]
    return members.reindex(columns=columns),corr


def run_signal_study(minute,spec,*,output_dir="results",metadata=None):
    """Full development screen; no trading or reserved test data access."""
    configs={f"p{i:03d}":dict(zip(spec.axes,v))
             for i,v in enumerate(product(*spec.axes.values()))}
    panels={}; targets={}
    for r in spec.representations:
        print(f"Building {r} observations for {len(configs)} configurations...",flush=True)
        p=spec.observe(minute,r,configs)
        p.signals.index=_index(p.signals.index)
        if list(p.signals.columns)!=list(configs):
            raise ValueError("Observation provider changed the candidate grid.")
        panels[r]=p
        targets[r]=forward_returns(minute.close,p.signals.index,spec.return_windows,p.target_deadline)
        print(f"  {len(p.signals):,} eligible completed observations",flush=True)
    print(f"Testing {len(configs)*len(panels)*len(spec.return_windows):,} comparisons "
          f"with {spec.block_days}-day blocks...",flush=True)
    tests=directional_tests(panels,targets,block_days=spec.block_days,n_boot=spec.n_boot,
                            seed=spec.seed,alpha=spec.alpha,
                            min_direction_observations=spec.min_direction_observations)
    stats=dict(tests.attrs)
    for name in spec.axes:
        tests[name]=tests.candidate_id.map(lambda c:configs[c][name])
    plateaus=grid_selection(tests,spec,configs)
    members,corr=redundancy_filter(plateaus,panels,spec.correlation_threshold)
    out=Path(output_dir)/(spec.name+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    tests.to_csv(out/"predictive_power.csv",index=False)
    plateaus.to_csv(out/"plateaus.csv",index=False)
    members.to_csv(out/"signal_groups.csv",index=False)
    corr.to_csv(out/"signal_correlations.csv")
    pd.DataFrame.from_dict(configs,orient="index").rename_axis("candidate_id").to_csv(out/"parameters.csv")
    selected=members.loc[members.representative.eq(True)] if len(members) else members
    summary=dict(study=spec.name,representations=list(spec.representations),axes=spec.axes,
                 windows=list(spec.return_windows),n_boot=spec.n_boot,seed=spec.seed,alpha=spec.alpha,
                 minimum_plateau_points=spec.min_plateau,correlation_threshold=spec.correlation_threshold,
                 minimum_direction_observations=spec.min_direction_observations,
                 **stats,significant_comparisons=int(tests.significant_positive.sum()),
                 plateaus=len(plateaus),representatives=len(selected),
                 observation_counts={r:len(p.signals) for r,p in panels.items()},
                 metadata=metadata or {})
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"Significant: {summary['significant_comparisons']} | plateaus: {len(plateaus)} | "
          f"representatives: {len(selected)}",flush=True)
    print("Results:",out.resolve(),flush=True)
    return out,tests,plateaus
