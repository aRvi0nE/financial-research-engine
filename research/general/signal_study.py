"""Shared session observation contract and correlation grouping."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .forecast_validation import correlation_filter,group_correlation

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
    return _complete_groups(plateaus,members,variable,metadata),corr

def _complete_groups(plateaus,members,variable,metadata):
    columns=["representation","candidate_id","indicator","group","representative",
             "correlation_status","supported_windows"]
    group=int(members.group.max()) if len(members) else 0
    extra=[]
    for c in metadata:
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
    return members.reindex(columns=columns)

def groups_from_saved_correlations(plateaus,corr,threshold):
    """Reapply exactly the grouping rule to a trusted matching correlation matrix."""
    metadata={f"{r}|{cid}":(r,cid) for r,cid in sorted(set(zip(plateaus.representation,plateaus.candidate_id)))}
    variable=list(corr.columns)
    if variable != [k for k in metadata if k in variable]:
        raise ValueError("Invalid saved correlation candidate order.")
    a=corr.to_numpy(float)
    if len(variable) and (not np.isfinite(a).all() or not np.allclose(a,a.T,rtol=0,atol=1e-12)
                           or not np.allclose(np.diag(a),1.,rtol=0,atol=1e-12)
                           or (np.abs(a)>1+1e-12).any()):
        raise ValueError("Invalid saved correlations.")
    _,members,_=group_correlation(corr,threshold)
    members["correlation_status"]="TESTED"
    return _complete_groups(plateaus,members,variable,metadata)
