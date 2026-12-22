"""Exploratory rolling pair diagnostics, not a directional strategy or backtest."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from pair_discovery import PairScreenSpec, aggregate_prices, correlation_tables, holm, _test_pair
from research.general.config import ResearchProtocol
from research.general.panel_data import bar_minutes
from research.general.pipeline import schedule, _scope_identity
from research.general.runtime import ordered_map
from research.general.resource_arrays import panel_digest


@dataclass(frozen=True)
class RollingPairSpec:
    frequency: str
    lookback_days: tuple[int, ...]
    forward_days: tuple[int, ...]
    step_days: int
    min_contiguous_fraction: float
    min_correlation: float
    adf_lags: int
    alpha: float

    def __post_init__(self):
        bar_minutes(self.frequency)
        if (type(self.step_days) is not int or self.step_days < 1 or
            not self.lookback_days or not self.forward_days or
            len(set(self.lookback_days)) != len(self.lookback_days) or
            len(set(self.forward_days)) != len(self.forward_days) or
            any(type(n) is not int or n < 1 for n in (*self.lookback_days, *self.forward_days)) or
            any(n % self.step_days for n in self.forward_days) or
            not 0 < self.min_contiguous_fraction <= 1 or
            not 0 <= self.min_correlation < 1 or not 0 < self.alpha < 1 or
            type(self.adf_lags) is not int or self.adf_lags < 0):
            raise ValueError("Invalid rolling protocol; forward days must be multiples of step days")
        for days in (*self.lookback_days, *self.forward_days):
            self.test_spec(days)

    def test_spec(self, days):
        # Reuse the audited EG/ADF implementation and enforce a minimum
        # contiguous number of bars; no interpolation and no adaptive lag search.
        return PairScreenSpec(self.frequency, self.min_correlation,
                              math.ceil(days*self.min_contiguous_fraction),
                              self.adf_lags, self.alpha, 2/3, 84)


def phase_plan(index, spec):
    """Independent forward samples at each horizon, using shared outer boundaries.

    Past estimation may use earlier prices, but a forward sample is wholly
    within its named historical/outer-development period. A monthly phase
    origin resets at the next fold; no future window crosses that boundary.
    """
    folds = schedule(index, ResearchProtocol(horizons=("1d",)))
    if not folds:
        raise ValueError("No complete outer development folds")
    start = index[0].ceil("D") + pd.Timedelta(days=max(spec.lookback_days))
    phases = [("history", start, folds[0][0])]
    phases += [(f"fold_{i:02d}", a, b) for i,(a,b,_,_) in enumerate(folds,1)]
    anchors=[]
    for phase, lo, hi in phases:
        for i, t in enumerate(pd.date_range(lo, hi, freq=f"{spec.step_days}D", inclusive="left")):
            horizons=tuple(h for h in spec.forward_days if i % (h//spec.step_days) == 0
                           and t + pd.Timedelta(days=h) <= hi)
            anchors.append((phase,t,horizons))
    return anchors


def attached_run(values, end):
    """Contiguous finite paired prices attached to the relevant window boundary.

    End=True uses a suffix ending at the decision timestamp. Future uses
    a prefix from the very first subsequent bar; never prefer an old or
    late convenient stationary segment across a gap.
    """
    valid = np.isfinite(values).all(axis=1)
    if end:
        missing=np.flatnonzero(~valid)
        return slice(int(missing[-1])+1 if len(missing) else 0, len(values))
    missing=np.flatnonzero(~valid)
    return slice(0,int(missing[0]) if len(missing) else len(values))


def _window(prices, start, end, frequency):
    """Exact (start, end] grid, preserving even leading/trailing missing bars."""
    ix=pd.date_range(start+pd.Timedelta(frequency),end,freq=frequency)
    return prices.reindex(ix)


def _pair_job(job):
    pair, values, ix, lookback, futures, spec, corr, overlap = job
    past_spec=spec.test_spec(lookback)
    run=attached_run(values,True)
    v=values[run]; t=ix[run]
    p=_test_pair((pair,v,t,past_spec,None,None))
    p.update(lookback_days=lookback, correlation=corr, return_observations=overlap,
             comparable=bool(p["status"]=="TESTED" and p["i1_compatible"] and p["beta"]>0))
    p["nominal_pass"]=bool(p["comparable"] and p["p_pair"]<spec.alpha)
    p["half_life_days"]=float(p["half_life_bars"]*bar_minutes(spec.frequency)/1440)
    rows=[]
    # The control group is equally eligible and has an I(1)-compatible positive
    # hedge, but did not meet the cointegration p-value threshold.
    if not p["comparable"]:
        return p, rows
    k=int(p["orientation"]); a=float(p["intercept"]); b=float(p["beta"])
    past_spread=v[:,k]-a-b*v[:,1-k]
    past_std=float(np.std(past_spread,ddof=1)); past_mean=float(np.mean(past_spread))
    for horizon, fv, fi in futures:
        fspec=spec.test_spec(horizon)
        take=attached_run(fv,False); w=fv[take]; ti=fi[take]
        f=_test_pair((pair,w,ti,fspec,k,None))
        row=dict(asset_a=pair[0],asset_b=pair[1],lookback_days=lookback,forward_days=horizon,
                 refit_status=f["status"],forward_observations=len(w),
                 forward_segment_start=f["segment_start"],forward_segment_end=f["segment_end"],
                 orientation=k,past_beta=b,past_intercept=a,refit_beta=f["beta"],
                 refit_p=f["p_raw"],refit_i1_compatible=f["i1_compatible"],
                 refit_testable=f["status"]=="TESTED",frozen_testable=False,
                 frozen_p=np.nan,mean_shift_z=np.nan,std_ratio=np.nan,beta_relative_change=np.nan,
                 frozen_status="INSUFFICIENT_CONTIGUOUS_HISTORY")
        row["refit_pass"]=bool(row["refit_testable"] and f["i1_compatible"] and f["beta"]>0 and f["p_raw"]<spec.alpha)
        if np.isfinite(f["beta"]): row["beta_relative_change"]=float((f["beta"]-b)/b)
        if len(w)>=fspec.min_bars:
            # Independently test the already frozen spread even if the refitted
            # Engle-Granger model cannot be estimated. ADF with a constant may
            # accept a shifted equilibrium; report the standardized shift too.
            from statsmodels.tsa.stattools import adfuller
            s=w[:,k]-a-b*w[:,1-k]
            try:
                if np.std(s)<=1e-12: raise ValueError("Degenerate frozen spread")
                pv=float(adfuller(s,maxlag=spec.adf_lags,regression="c",autolag=None)[1])
                if not np.isfinite(pv): raise ValueError("Nonfinite frozen-spread p-value")
                row.update(frozen_p=pv,frozen_testable=True,frozen_status="TESTED")
                if past_std>1e-12:
                    row.update(mean_shift_z=float((np.mean(s)-past_mean)/past_std),
                               std_ratio=float(np.std(s,ddof=1)/past_std))
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                row.update(frozen_status="NONTESTABLE",frozen_reason=str(exc))
        row["frozen_pass"]=bool(row["frozen_testable"] and row["frozen_p"]<spec.alpha)
        rows.append(row)
    return p, rows


PAST_COLS=["asset_a","asset_b","lookback_days","status","comparable","nominal_pass","p_pair","correlation"]
FUTURE_COLS=["asset_a","asset_b","lookback_days","forward_days","refit_status","refit_p","refit_testable","refit_i1_compatible","refit_beta","refit_pass","frozen_p","frozen_testable","frozen_pass","mean_shift_z","std_ratio","beta_relative_change"]


def inspect_anchor(prices, roster, phase, t, horizons, spec):
    """One fixed causal roster and all declared lookbacks (no winner picking)."""
    pairs=list(combinations(roster,2)); family_size=len(pairs)*len(spec.lookback_days)
    past_frames=[]; future_rows=[]; counts=[]
    fw={h:_window(prices.loc[:,roster],t,t+pd.Timedelta(days=h),spec.frequency) for h in horizons}
    for lookback in spec.lookback_days:
        pw=_window(prices.loc[:,roster],t-pd.Timedelta(days=lookback),t,spec.frequency)
        corr, count=correlation_tables(pw,max(2,spec.test_spec(lookback).min_bars-1))
        plans=[(pair,float(corr.loc[pair[0],pair[1]]),int(count.loc[pair[0],pair[1]])) for pair in pairs
               if pd.notna(corr.loc[pair[0],pair[1]]) and corr.loc[pair[0],pair[1]]>=spec.min_correlation]
        # Extract two columns per job; the shared pool bounds in-flight copies.
        jobs=((pair,pw.loc[:,list(pair)].to_numpy(),pw.index,lookback,
               [(h,f.loc[:,list(pair)].to_numpy(),f.index) for h,f in fw.items()],spec,c,n)
              for pair,c,n in plans)
        rows=[]
        for i,(p,f) in enumerate(ordered_map(_pair_job,jobs,parallel=len(plans)>1),1):
            rows.append(p); future_rows.extend(f)
            if i%100==0 or i==len(plans):
                print(f"    {lookback}d: {i}/{len(plans)} correlated pairs",flush=True)
        df=pd.DataFrame(rows) if rows else pd.DataFrame(columns=PAST_COLS)
        past_frames.append(df)
        counts.append(dict(lookback_days=lookback,possible_pairs=len(pairs),correlation_passes=len(plans),
                           tested=int((df.status=="TESTED").sum()),comparable=int(df.comparable.sum())))
    p=pd.concat(past_frames,ignore_index=True) if past_frames else pd.DataFrame(columns=PAST_COLS)
    p["p_holm"]=holm(p.p_pair.fillna(1).to_numpy(dtype=float),family_size=family_size)
    p["holm_pass"]=p.comparable.astype(bool)&(p.p_holm<spec.alpha)
    p["phase"]=phase; p["anchor"]=str(t); p["family_size"]=family_size
    f=pd.DataFrame(future_rows) if future_rows else pd.DataFrame(columns=FUTURE_COLS)
    f=f.merge(p[["asset_a","asset_b","lookback_days","correlation","nominal_pass","holm_pass"]],
              on=["asset_a","asset_b","lookback_days"],how="left",validate="many_to_one")
    # Per date and forward horizon, adjust each diagnostic family across ALL
    # possible pair/lookback hypotheses (including skipped tests as p=1).
    for kind in ("refit","frozen"):
        f[f"{kind}_p_holm"]=np.nan
        for h,group in f.groupby("forward_days"):
            f.loc[group.index,f"{kind}_p_holm"]=holm(group[f"{kind}_p"].fillna(1).to_numpy(dtype=float),family_size=family_size)
        f[f"{kind}_holm_pass"]=f[f"{kind}_pass"].astype(bool)&(f[f"{kind}_p_holm"]<spec.alpha)
    f["phase"]=phase; f["anchor"]=str(t); f["family_size"]=family_size
    for c in counts:
        sub=p.loc[p.lookback_days==c["lookback_days"]]
        c.update(nominal_pass=int(sub.nominal_pass.sum()),holm_pass=int(sub.holm_pass.sum()))
    return p,f,dict(phase=phase,anchor=str(t),horizons=list(horizons),roster=list(roster),counts=counts)


def _atomic_json(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)); os.replace(tmp,path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_anchor(folder,p,f,meta):
    folder.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix="partial_",dir=folder.parent))
    try:
        p.to_csv(stage/"past.csv",index=False); f.to_csv(stage/"future.csv",index=False)
        _atomic_json(stage/"meta.json",dict(**meta,hashes={n:_sha(stage/n) for n in ("past.csv","future.csv")}))
        stage.rename(folder)
    finally:
        if stage.exists(): shutil.rmtree(stage)


def _read_anchor(folder,phase,t,horizons,roster):
    m=json.loads((folder/"meta.json").read_text())
    if (m["phase"],m["anchor"],m["horizons"],m["roster"])!=(phase,str(t),list(horizons),list(roster)):
        raise ValueError(f"Snapshot identity mismatch: {folder}")
    for n in ("past.csv","future.csv"):
        if _sha(folder/n)!=m["hashes"][n]: raise ValueError(f"Snapshot checksum mismatch: {folder/n}")
    return pd.read_csv(folder/"past.csv"),pd.read_csv(folder/"future.csv"),m


def _rate(k,n): return float(k/n) if n else None


def _group_metrics(frame):
    result=dict(predictions=len(frame),anchors=int(frame.anchor.nunique()))
    for kind in ("refit","frozen"):
        valid=frame[f"{kind}_testable"].astype(bool); good=frame[f"{kind}_pass"].astype(bool)&valid
        n=int(valid.sum()); k=int(good.sum())
        result.update({f"{kind}_testable":n,f"{kind}_missing":len(frame)-n,
                       f"{kind}_passes":k,f"{kind}_rate":_rate(k,n),
                       f"{kind}_holm_passes":int(frame[f"{kind}_holm_pass"].astype(bool).sum())})
    for column in ("mean_shift_z","std_ratio","beta_relative_change"):
        x=pd.to_numeric(frame[column],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        if column!="std_ratio": x=x.abs()
        name="median_"+("abs_" if column!="std_ratio" else "")+column
        result[name]=round(float(x.median()),10) if len(x) else None
    return result


def _matched_delta(frame,state,kind):
    """Same-date, same-correlation-bin comparison; every date weighs equally.

    Only complete, testable groups contribute. Within date average the bin
    differences using the smaller group's count, not the total pair count.
    This is descriptive: overlapping histories and shared assets preclude
    treating each pair as an independent trial.
    """
    sub=frame.loc[frame[f"{kind}_testable"].astype(bool)].copy()
    sub["bin"]=pd.cut(sub.correlation,[-1,.6,.7,.8,.9,1.000001],right=False)
    dates=[]
    for _,day in sub.groupby("anchor"):
        ds=[]; weights=[]
        for _,bin_frame in day.groupby("bin",observed=True):
            yes=bin_frame.loc[bin_frame[state].astype(bool),f"{kind}_pass"]
            no=bin_frame.loc[~bin_frame[state].astype(bool),f"{kind}_pass"]
            if len(yes) and len(no):
                ds.append(float(yes.mean()-no.mean())); weights.append(min(len(yes),len(no)))
        if ds: dates.append(float(np.average(ds,weights=weights)))
    return dict(matched_dates=len(dates),mean_difference_pp=float(100*np.mean(dates)) if dates else None,
                positive_dates=sum(x>0 for x in dates))


def prediction_summary(future, spec):
    rows=[]
    scopes=[("history",future.loc[future.phase=="history"]),
            ("development_evaluation",future.loc[future.phase!="history"])]
    scopes += [(k,v) for k,v in future.groupby("phase") if k!="history"]
    for period,frame in scopes:
        for lookback in spec.lookback_days:
            for horizon in spec.forward_days:
                x=frame.loc[(frame.lookback_days==lookback)&(frame.forward_days==horizon)]
                for state in ("nominal_pass","holm_pass"):
                    yes=x.loc[x[state].astype(bool)]; no=x.loc[~x[state].astype(bool)]
                    rows.append(dict(period=period,lookback_days=lookback,forward_days=horizon,state=state,
                                     recent_pass=_group_metrics(yes),recent_fail=_group_metrics(no),
                                     matched_refit=_matched_delta(x,state,"refit"),matched_frozen=_matched_delta(x,state,"frozen")))
    return rows


def episodes(past, spec):
    """Runs of passing overlapping snapshots; gaps censor, observed failures end.

    Left-censored runs start without an observed adjacent failure; right-
    censored runs end without one. Never infer regime duration from missing
    data, roster changes, correlation-screen removal or across phase boundaries.
    """
    rows=[]; step=pd.Timedelta(days=spec.step_days)
    for (phase,a,b,lookback),group in past.groupby(["phase","asset_a","asset_b","lookback_days"]):
        g=group.sort_values("anchor"); times=pd.to_datetime(g.anchor,utc=True)
        for state in ("nominal_pass","holm_pass"):
            start=None; length=0; left=True; last=None; last_tested=False; last_pass=False
            def emit(censored):
                if start is not None:
                    rows.append(dict(phase=phase,asset_a=a,asset_b=b,lookback_days=lookback,state=state,
                                     first_pass=str(start),last_pass=str(last),consecutive_passes=length,
                                     observed_span_days=(length-1)*spec.step_days,left_censored=left,right_censored=censored))
            for t,(_,r) in zip(times,g.iterrows()):
                adjacent=last is not None and t-last==step
                tested=r.status=="TESTED"; passed=tested and bool(r[state])
                if start is not None and (not adjacent or not passed):
                    emit(censored=not(adjacent and tested)); start=None; length=0
                if passed:
                    if start is None:
                        start=t; left=not(adjacent and last_tested and not last_pass)
                    length+=1
                last=t; last_tested=tested; last_pass=passed
            if start is not None: emit(True)
    return pd.DataFrame(rows,columns=["phase","asset_a","asset_b","lookback_days","state","first_pass","last_pass",
                                      "consecutive_passes","observed_span_days","left_censored","right_censored"])


def _pair_frequencies(past, ep):
    rows=[]
    for (phase,a,b,lookback),g in past.groupby(["phase","asset_a","asset_b","lookback_days"]):
        n=int((g.status=="TESTED").sum()); c=int(g.comparable.astype(bool).sum())
        k=int(g.nominal_pass.astype(bool).sum()); h=int(g.holm_pass.astype(bool).sum())
        sub=ep.loc[(ep.phase==phase)&(ep.asset_a==a)&(ep.asset_b==b)&(ep.lookback_days==lookback)&(ep.state=="nominal_pass")]
        complete=sub.loc[~sub.left_censored.astype(bool)&~sub.right_censored.astype(bool)]
        rows.append(dict(phase=phase,asset_a=a,asset_b=b,lookback_days=int(lookback),tested=n,comparable=c,
                         nominal_pass=k,holm_pass=h,nominal_rate=_rate(k,n),holm_rate=_rate(h,n),
                         nominal_episodes=len(sub),fully_observed_episodes=len(complete),
                         median_complete_episode_observed_span_days=float(complete.observed_span_days.median()) if len(complete) else None))
    return pd.DataFrame(rows,columns=["phase","asset_a","asset_b","lookback_days","tested","comparable","nominal_pass","holm_pass",
                                      "nominal_rate","holm_rate","nominal_episodes","fully_observed_episodes","median_complete_episode_observed_span_days"])


def _plot_persistence(comparison,folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[r for r in comparison if r["period"]=="development_evaluation" and r["state"]=="nominal_pass"]
    x=np.arange(len(rows)); width=.36
    labels=[f'{r["lookback_days"]}d → {r["forward_days"]}d' for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(max(10,len(rows)*2.5),4.8),sharey=True)
    for ax,kind,title in zip(axes,("frozen","refit"),("Frozen hedge spread ADF","Re-estimated cointegration")):
        for group,offset,label,color in (("recent_pass",-width/2,"Recent nominal pass","#31688e"),("recent_fail",width/2,"Recent nominal fail","#b0b0b0")):
            vals=[r[group][f"{kind}_rate"] for r in rows]
            ax.bar(x+offset,[100*v if v is not None else 0 for v in vals],width,label=label,color=color)
            for i,(v,r) in enumerate(zip(vals,rows)):
                ax.text(x[i]+offset,100*v+1 if v is not None else 1,
                        f'n={r[group][f"{kind}_testable"]}' if v is not None else 'n/a',ha="center",va="bottom",fontsize=8)
        ax.set_title(title);ax.set_xticks(x,labels,rotation=35,ha="right");ax.set_ylim(0,110);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Forward test pass rate (%)");axes[0].legend(fontsize=8,loc="upper left")
    fig.suptitle("Development evaluation only: descriptive conditional rates (not independent trials)")
    fig.tight_layout();fig.savefig(folder/"persistence.png",dpi=150);plt.close(fig)


def run_rolling_pair_discovery(*,data,loader,cutoff,spec,output_dir,resume_run=None):
    import scipy, statsmodels
    boundary=pd.Timestamp(cutoff)
    if boundary.tz is None: raise ValueError("Explicit UTC cutoff required")
    boundary=boundary.tz_convert("UTC")
    panel=loader.load(data,boundary)
    if not len(panel) or panel.index[-1]>=boundary: raise ValueError("Holdout exposure or empty development panel")
    if loader.screen is None: raise ValueError("Historical liquidity screen required")
    prices=aggregate_prices(panel,loader.frequency,spec.frequency)
    membership=loader.screen.membership(panel)
    plans=phase_plan(panel.index,spec)
    if not plans: raise ValueError("No rolling snapshots")
    print("Hashing development data for verified snapshot recovery",flush=True)
    code=_scope_identity(None)
    code.update({p.name:_sha(p) for p in (Path(__file__),Path(__file__).with_name("pair_discovery.py"))})
    manifest=dict(method="rolling_pair_diagnostic_v1",spec=asdict(spec), data_hash=panel_digest(panel),
                  exclusive_cutoff=str(boundary),holdout_evaluated=False,screen=asdict(loader.screen),
                  delistings=[asdict(x) for x in loader.delistings],native_frequency=loader.frequency,
                  development_start=str(panel.index[0]),development_end=str(panel.index[-1]),
                  statsmodels=statsmodels.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,code=code,
                  schedule=[(phase,str(t),hs) for phase,t,hs in plans])
    # Canonicalize tuples so JSON identity checks are exact.
    manifest=json.loads(json.dumps(manifest))
    del panel
    out=Path(resume_run).expanduser() if resume_run else Path(output_dir)/("rolling_pair_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    if resume_run:
        if json.loads((out/"manifest.json").read_text())!=manifest: raise ValueError("Incompatible rolling resume inputs/config/code")
    else:
        out.mkdir(parents=True); _atomic_json(out/"manifest.json",manifest)
    # Exclusive filesystem lock prevents two processes writing one resumed run.
    import fcntl
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(f"Results: {out}",flush=True)
        past=[]; future=[]; snapshots=[]
        for i,(phase,t,horizons) in enumerate(plans,1):
            active=membership.loc[t.normalize()] if t.normalize() in membership.index else pd.Series(dtype=bool)
            roster=sorted((set(active.index[active.fillna(False).astype(bool)])|{loader.screen.benchmark})&set(prices.columns))
            roster=[s for s in roster if not any(d.symbol==s and d.notice<=t for d in loader.delistings)]
            folder=out/"snapshots"/(phase+"_"+t.strftime("%Y%m%d"))
            print(f"Snapshot {i}/{len(plans)} {phase} {t.date()} | {len(roster)} assets | future horizons {horizons}",flush=True)
            if folder.exists():
                p,f,m=_read_anchor(folder,phase,t,horizons,roster); print("    Recovered verified snapshot",flush=True)
            else:
                p,f,m=inspect_anchor(prices,roster,phase,t,horizons,spec); _save_anchor(folder,p,f,m)
            past.append(p); future.append(f); snapshots.append(m)
            _atomic_json(out/"summary.json",dict(status="IN_PROGRESS",holdout_evaluated=False,completed_snapshots=i,planned_snapshots=len(plans)))
        p=pd.concat(past,ignore_index=True); f=pd.concat(future,ignore_index=True)
        p.to_csv(out/"rolling_states.csv",index=False); f.to_csv(out/"forward_results.csv",index=False)
        ep=episodes(p,spec); ep.to_csv(out/"episodes.csv",index=False)
        _pair_frequencies(p,ep).to_csv(out/"pair_persistence.csv",index=False)
        comparison=prediction_summary(f,spec)
        _plot_persistence(comparison,out)
        flat=[]
        for r in comparison:
            flat.append({**{k:v for k,v in r.items() if not isinstance(v,dict)},
                         **{key+"_"+k:v for key in ("recent_pass","recent_fail","matched_refit","matched_frozen") for k,v in r[key].items()}})
        pd.DataFrame(flat).to_csv(out/"persistence_summary.csv",index=False)
        overview=[]
        for phase in sorted({m["phase"] for m in snapshots}):
            ms=[m for m in snapshots if m["phase"]==phase]
            for lb in spec.lookback_days:
                cs=[c for m in ms for c in m["counts"] if c["lookback_days"]==lb]
                sub=ep.loc[(ep.phase==phase)&(ep.lookback_days==lb)&(ep.state=="nominal_pass")]
                totals={k:sum(c[k] for c in cs) for k in ("possible_pairs","correlation_passes","tested","comparable","nominal_pass","holm_pass")}
                overview.append(dict(phase=phase,lookback_days=lb,snapshots=len(ms),**totals,
                                     nominal_rate=_rate(totals["nominal_pass"],totals["tested"]),
                                     holm_rate=_rate(totals["holm_pass"],totals["tested"]),
                                     observed_nominal_episodes=len(sub),fully_observed_nominal_episodes=int((~sub.left_censored.astype(bool)&~sub.right_censored.astype(bool)).sum())))
        _atomic_json(out/"summary.json",dict(status="COMPLETE",holdout_evaluated=False,snapshot_count=len(plans),
                                             scope="exploratory rates, not strategy confirmation or profitability",overview=overview,prediction=comparison))
    print(f"Complete: {out}",flush=True)
    return out
