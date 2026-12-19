"""Repeat the entire research pipeline using expanding chronological prefixes.

Run from the existing project root:
    python -m research.full_walk_forward [results/run-folder]

The existing train.csv is the only price input. No test.csv, saved signal
selection, previous predictive-power results or trained weights are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import STRATEGY
from research import cusum, predictive_power, sampling, signals
from research.backtest import _fixed_representations
from research.correlation import latest_run
from research.data import load_data
from research.engine import (
    CALIBRATION_FRACTION, ADAPTIVE_DAYS, CUSUM_SPAN, CUSUM_THRESHOLD,
    HORIZONS, N_BOOT, RANDOM_STATE, ALPHA,
)
from research.prices import validate_prices
from strategies.donchian import DEFAULT_LOOKBACKS, donchian_signal

INITIAL_YEARS = 4
EVAL_MONTHS = 6
MIN_PLATEAU = 3
CORRELATION = 0.80
COST = 0.00105
POSITION_THRESHOLD = 0.05
FREQUENCIES = ("1min", "5min", "15min", "1h", "4h")
VERSION = "1.0"


def _hours(p):
    return int(pd.Timedelta(p) / pd.Timedelta(hours=1))


def grid():
    # Keep the original sixteen coarse points, insert four approximately
    # geometrically spaced whole-hour points between each adjacent pair.
    coarse = [_hours(p) for p in DEFAULT_LOOKBACKS]
    hours = []
    for a,b in zip(coarse[:-1],coarse[1:]):
        hours.extend(np.rint(np.geomspace(a,b,6)[:-1]).astype(int).tolist())
    hours.append(coarse[-1])
    if len(hours)!=76 or sorted(set(hours))!=hours or hours[0]!=12 or hours[-1]!=8760:
        raise ValueError("Frozen 76-point lookback grid could not be reconstructed.")
    return tuple(f"{h}h" for h in hours)


def _key(config):
    r,p = config
    return (FREQUENCIES.index(r), _hours(p))


def _plateaus(results, parameters):
    """Separate significant consecutive runs for each representation and horizon."""
    rows = []
    for r in FREQUENCIES:
        for h in HORIZONS:
            subset = results.loc[(results.representation==r)
                                 & (results.return_horizon_days==h)]
            if subset.lookback.duplicated().any():
                raise RuntimeError("Duplicate predictive-power comparison.")
            passing = set(subset.loc[(subset.adjusted_p<ALPHA)
                                    & (subset.difference_pct>0),"lookback"])
            run = []
            for p in (*parameters, None):
                if p in passing:
                    run.append(p)
                    continue
                if len(run)>=MIN_PLATEAU:
                    a,b = _hours(run[0]),_hours(run[-1])
                    # Closest tested passing point to the arithmetic midpoint.
                    # Exact equidistance: choose the longer lookback.
                    selected=min(run,key=lambda v:(abs(2*_hours(v)-a-b),-_hours(v)))
                    rows.append({
                        "representation":r,"return_horizon_days":int(h),
                        "first_lookback":run[0],"last_lookback":run[-1],
                        "significant_grid_points":len(run),
                        "midpoint_hours":(a+b)/2,"selected_lookback":selected,
                    })
                run=[]
    return rows


def _cluster(plateaus, X):
    """Deterministic complete-link clustering; most representative member."""
    candidates = sorted({(x["representation"],x["selected_lookback"])
                         for x in plateaus}, key=_key)
    if not candidates:
        return [],[],pd.DataFrame()
    selected_X=X.loc[:,candidates].to_numpy(dtype=float)
    if (selected_X.std(axis=0)==0).any():
        raise RuntimeError("A plateau representative unexpectedly has a constant state.")
    corr=np.atleast_2d(np.corrcoef(selected_X,rowvar=False))
    if not np.isfinite(corr).all() or corr.shape!=(len(candidates),len(candidates)):
        raise RuntimeError("Undefined signal correlation.")
    abs_corr=np.clip(np.abs(corr),0,1)
    groups=[(i,) for i in range(len(candidates))]
    # Complete-link: every pair in the merged group must meet threshold.
    # Among possible merges choose the strongest minimum correlation;
    # exact ties resolved by ordered candidate indices, never performance.
    while True:
        best=None
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                value=float(abs_corr[np.ix_(groups[i],groups[j])].min())
                if value<CORRELATION:
                    continue
                key=(-value,groups[i],groups[j])
                if best is None or key<best[0]:
                    best=(key,i,j)
        if best is None:
            break
        _,i,j=best
        merged=tuple(sorted(groups[i]+groups[j]))
        groups=sorted([g for k,g in enumerate(groups) if k not in (i,j)]+[merged])
    reps=[]
    membership=[]
    for group_id,g in enumerate(groups,1):
        # The diagonal term is equal for all members. Including it does not
        # change which member has the highest mean absolute correlation.
        representative=min(g,key=lambda i:(-float(abs_corr[i,list(g)].mean()),i))
        reps.append(candidates[representative])
        for i in g:
            r,p=candidates[i]
            membership.append({"group":group_id,"representation":r,"lookback":p,
                               "representative":bool(i==representative)})
    names=[f"{r}/{p}" for r,p in candidates]
    return reps,membership,pd.DataFrame(corr,index=names,columns=names)


def _complete_events(train,X):
    """Same exact timestamp and common future-return rule as run_test."""
    t=pd.DatetimeIndex(train.timestamp).as_unit("ns")
    e=pd.DatetimeIndex(X.index).as_unit("ns")
    if (t.get_indexer(e)<0).any():
        raise RuntimeError("CUSUM event is missing from the training prices.")
    valid=np.ones(len(e),dtype=bool)
    for h in HORIZONS:
        valid &= t.get_indexer(e+pd.Timedelta(days=h))>=0
    return X.iloc[np.flatnonzero(valid)]


def _screen(train,parameters,folder):
    """Only receives a historical prefix, never evaluation observations."""
    ranking,bars=sampling.rank_sampling(
        train,frequencies=FREQUENCIES,calibration_fraction=CALIBRATION_FRACTION,
        adaptive_days=ADAPTIVE_DAYS,return_bars=True
    )
    ranking.to_csv(folder/"sampling_ranking.csv",index=False)
    recorded=ranking.attrs
    info={"sampling":recorded,"status":"INSUFFICIENT_DATA",
          "observations":0,"family_p":None,"selected_signals":[],
          "plateaus":0,"reason":None}
    print("  Sampling:",recorded["selected_methods"],flush=True)
    events=cusum.generate_events(
        train,span=CUSUM_SPAN,threshold=CUSUM_THRESHOLD,
        start=recorded["calibration_end"],end=recorded["evaluation_end"]
    )
    if events.empty:
        info["reason"]="No CUSUM events."
        return info,[],None
    try:
        X,_=signals.build_feature_matrix(bars,events,strategy=STRATEGY,parameters=parameters)
    except ValueError as exc:
        if str(exc).startswith("No common events have every feature available"):
            info["reason"]=str(exc)
            return info,[],None
        raise
    del bars,events
    X=_complete_events(train,X)
    info["observations"]=len(X)
    if X.empty:
        info["reason"]="No events with all four future returns known before cutoff."
        return info,[],None
    ndays=int((X.index[-1].normalize()-X.index[0].normalize()).days)+1
    info["event_calendar_days"]=ndays
    if ndays<4*max(HORIZONS):
        info["reason"]="Insufficient event calendar days for existing 180-day block test."
        return info,[],None
    # A constant signal cannot have a bullish-versus-bearish return
    # difference. Keep it as non-passing rather than abort the entire fold.
    # Conditioning here is on signal states and date availability only.
    valid_cols=X.nunique(axis=0)==2
    info["untestable_constant_signals"]=int((~valid_cols).sum())
    info["unavailable_representations"]=[r for r in FREQUENCIES if r not in recorded["selected_methods"]
                                         or recorded["selected_methods"][r] is None]
    Xtest=X.loc[:,valid_cols]
    if Xtest.shape[1]==0:
        info["reason"]="Every available signal has only one state."
        return info,[],None
    print(f"  Testing {Xtest.shape[1]*len(HORIZONS):,} comparisons on {len(Xtest):,} events...",
          flush=True)
    try:
        results,tested=predictive_power.run_test(
            train,Xtest,horizons=HORIZONS,n_boot=N_BOOT,random_state=RANDOM_STATE,
            return_events=True)
    except ValueError as exc:
        if str(exc) in ("Insufficient history for block bootstrap.","Degenerate bootstrap variance."):
            info["reason"]=str(exc)
            return info,[],None
        raise
    if not tested.equals(Xtest.index):
        raise RuntimeError("Common predictive-test events changed unexpectedly.")
    # Write all planned comparisons. Unavailable representations and constant
    # candidates cannot pass; do not pretend their missing statistic is zero.
    full=pd.MultiIndex.from_product([FREQUENCIES,parameters,HORIZONS],
            names=["representation","lookback","return_horizon_days"]).to_frame(index=False)
    all_results=full.merge(results,how="left",
              on=["representation","lookback","return_horizon_days"],validate="one_to_one")
    all_results["status"]=np.where(all_results.adjusted_p.isna(),"UNTESTABLE","TESTED")
    all_results["adjusted_p"]=all_results.adjusted_p.fillna(1.0)
    all_results.to_csv(folder/"predictive_power_results.csv",index=False)
    Xtest.to_csv(folder/"tested_features.csv")
    plateaus=_plateaus(all_results,parameters)
    reps,members,corr=_cluster(plateaus,Xtest)
    pd.DataFrame(plateaus,columns=["representation","return_horizon_days","first_lookback",
        "last_lookback","significant_grid_points","midpoint_hours","selected_lookback"]
        ).to_csv(folder/"plateaus.csv",index=False)
    pd.DataFrame(members,columns=["group","representation","lookback","representative"]
        ).to_csv(folder/"signal_groups.csv",index=False)
    if not corr.empty:
        corr.to_csv(folder/"signal_correlations.csv")
    info.update(
        status="SIGNALS_SELECTED" if reps else "NO_QUALIFYING_PLATEAU",
        reason=None if reps else "No three consecutive significant lookbacks.",
        family_p=float(results.attrs["family_p"]),
        observations=int(results.attrs["observations"]),
        comparisons_tested=int(results.attrs["comparisons"]),plateaus=len(plateaus),
        selected_signals=[{"representation":r,"lookback":p,"weight":1/len(reps),
                           "sampling_method":recorded["selected_methods"][r]}
                          for r,p in reps],
    )
    return info,reps,Xtest.loc[:,reps] if reps else None


def _targets(history,eval_times,reps,info,prior):
    if not reps:
        return np.zeros(len(eval_times),dtype=float)
    # Identical causal continuation used in the existing train/test backtest.
    # The sampling choice and calibration origin stay fixed through evaluation.
    bars=_fixed_representations(history,info["sampling"],reps)
    target=np.zeros(len(eval_times),dtype=float)
    for r,p in reps:
        close=validate_prices(bars[r])
        state=STRATEGY(close,p)
        if not isinstance(state,pd.Series) or not state.index.equals(close.index):
            raise RuntimeError("Unexpected strategy output.")
        values=state.to_numpy(dtype=float)
        if not (np.isnan(values)|np.isin(values,[-1,1])).all():
            raise RuntimeError("Invalid signal state.")
        idx=state.index.as_unit("ns")
        at_event=idx.searchsorted(prior.index.as_unit("ns"),side="right")-1
        if (at_event<0).any() or not np.array_equal(
            values[at_event],prior[(r,p)].to_numpy(dtype=float)
        ):
            raise RuntimeError(f"Signal continuation parity failed: {r}/{p}")
        at_close=idx.searchsorted(eval_times,side="left")-1
        if (at_close<0).any() or not np.isfinite(values[at_close]).all():
            raise RuntimeError(f"Selected signal not available when trading: {r}/{p}")
        target+=(values[at_close]==1)/len(reps)
    return np.clip(target,0,1)


def _simulate_pipeline(prices,targets,force_cash):
    """Original self-financing execution, plus mandatory cash in no-model folds."""
    prices=np.asarray(prices,dtype=float)
    if (len(prices)<2 or not np.isfinite(prices).all() or (prices<=0).any()
        or len(targets)!=len(prices) or len(force_cash)!=len(prices)):
        raise ValueError("Invalid execution inputs.")
    gross=np.ones(len(prices))
    gross[1:]=prices[1:]/prices[:-1]
    cash,asset=1.0,0.0
    equity=np.empty(len(prices))
    for i,(factor,target) in enumerate(zip(gross,targets)):
        asset*=factor
        wealth=cash+asset
        forced=force_cash[i] or i==len(prices)-1
        if forced:
            target=0.0
        difference=target*wealth-asset
        if abs(difference)>=POSITION_THRESHOLD*wealth or forced:
            delta=difference/(1+COST*target if difference>=0 else 1-COST*target)
            wealth-=COST*abs(delta)
            asset=target*wealth
            cash=wealth-asset
        equity[i]=wealth
    benchmark=prices/prices[0]/(1+COST)
    benchmark[-1]*=1-COST
    return equity,benchmark


def _sharpe(equity):
    returns=np.asarray(equity)/np.r_[1.0,np.asarray(equity)[:-1]]-1
    sd=returns.std(ddof=1)
    return float(np.sqrt(365)*returns.mean()/sd) if sd>1e-12 else 0.0


def _schedule(origin,end):
    first=origin+pd.DateOffset(years=INITIAL_YEARS)
    result=[]
    left=first
    while True:
        right=first+pd.DateOffset(months=(len(result)+1)*EVAL_MONTHS)
        if right>end:
            break
        result.append((left,right))
        left=right
    if not result:
        raise ValueError("Not enough training history for a complete evaluation fold.")
    return result


def run_full_walk_forward(run_folder=None):
    if STRATEGY is not donchian_signal:
        raise ValueError("This frozen duration-grid version requires the existing Donchian strategy.")
    if (tuple(sampling.DEFAULT_FREQUENCIES)!=FREQUENCIES
        or CALIBRATION_FRACTION!=0.20 or ADAPTIVE_DAYS!=30 or CUSUM_SPAN!=100
        or CUSUM_THRESHOLD!=1.0 or tuple(HORIZONS)!=(1,7,30,90)
        or N_BOOT!=4999 or RANDOM_STATE!=42 or ALPHA!=0.05):
        raise ValueError("Existing research-engine settings differ from frozen methodology.")
    source=latest_run() if run_folder is None else Path(run_folder)
    summary=json.loads((source/"summary.json").read_text())
    if summary["strategy"]!=STRATEGY.__name__:
        raise ValueError("Original training file belongs to a different strategy.")
    train_file=source/"train.csv"
    meta=summary["training"]
    cols={"timestamp","close","volume","quote_volume","trade_count"}
    data=load_data(pd.read_csv(train_file,usecols=lambda c:c in cols))
    t=pd.DatetimeIndex(data.timestamp).as_unit("ns")
    if (len(data)!=meta["rows"] or t[0]!=pd.Timestamp(meta["start"])
        or t[-1]!=pd.Timestamp(meta["end"]) or t[-1]>=pd.Timestamp(meta["exclusive_cutoff"])):
        raise ValueError("train.csv does not match the recorded training partition.")
    origin=t[0].ceil("D")
    end=t[-1].floor("D")
    folds=_schedule(origin,end)
    parameters=grid()
    output=source/"full_walk_forward"
    output.mkdir(exist_ok=True)
    stat=train_file.stat()
    manifest={
        "version":VERSION,"training_run":source.name,"source_bytes":stat.st_size,
        "source_mtime_ns":stat.st_mtime_ns,
        "training_start":t[0].isoformat(),"training_end":t[-1].isoformat(),
        "parameters":list(parameters),"initial_years":INITIAL_YEARS,
        "evaluation_months":EVAL_MONTHS,"plateau_min_points":MIN_PLATEAU,
        "absolute_correlation_threshold":CORRELATION,"frequencies":list(FREQUENCIES),
        "horizons":list(HORIZONS),"bootstrap_draws":N_BOOT,"bootstrap_seed":RANDOM_STATE,
        "bootstrap_block_days":2*max(HORIZONS),"cost_per_side":COST,
        "position_change_threshold":POSITION_THRESHOLD,"alpha":ALPHA,
        "no_model_rule":"force cash at first evaluation close, including sub-threshold exposure",
    }
    manifest_path=output/"method.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=manifest:
            raise ValueError("Existing full_walk_forward folder uses different settings or prices. Preserve or rename it.")
    else:
        if any(output.iterdir()):
            raise ValueError("Existing nonempty results folder lacks a method manifest.")
        manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    all_targets=[]
    force_cash_starts=[]
    reports=[]
    print(f"{len(folds)} complete six-month folds; {len(parameters)} lookbacks. Reserved test file not opened.",
          flush=True)
    for i,(left,right) in enumerate(folds,1):
        a,b=t.searchsorted([left,right],side="right")
        eval_times=t[a:b]
        if len(eval_times)<2:
            raise ValueError("Evaluation fold has insufficient price observations.")
        fold_dir=output/f"fold_{i:02d}"
        fold_dir.mkdir(exist_ok=True)
        record_path=fold_dir/"fold_summary.json"
        targets_path=fold_dir/"evaluation_targets.npy"
        print(f"\nFold {i}/{len(folds)}: training through {left.date()}, evaluating through {right.date()}",
              flush=True)
        if record_path.exists():
            report=json.loads(record_path.read_text())
            target=np.load(targets_path,allow_pickle=False)
            if (report["evaluation_start"]!=left.isoformat()
                or report["evaluation_end"]!=right.isoformat()):
                raise ValueError("Cached fold dates do not match method.")
            print("  Reusing completed fold.",flush=True)
        else:
            report,reps,prior=_screen(data.iloc[:a],parameters,fold_dir)
            # No evaluation data enters _screen. The extended data is
            # provided ONLY after selection, for causal signal execution.
            target=_targets(data.iloc[:b],eval_times,reps,report,prior)
            report.update(fold=i,training_start=t[0].isoformat(),
                          training_end=left.isoformat(),evaluation_start=left.isoformat(),
                          evaluation_end=right.isoformat())
            np.save(targets_path,target,allow_pickle=False)
            # Summary is the completion marker, written last.
            temp=record_path.with_suffix(".tmp")
            temp.write_text(json.dumps(report,indent=2)+"\n")
            temp.replace(record_path)
        if (target.shape!=(len(eval_times),) or not np.isfinite(target).all()
            or (target<0).any() or (target>1).any()):
            raise RuntimeError("Invalid evaluation targets.")
        print(f"  {report['status']}: {len(report['selected_signals'])} signals.",flush=True)
        if report["reason"]:
            print("  ",report["reason"],flush=True)
        for signal in report["selected_signals"]:
            print(f"  {signal['representation']} / {signal['lookback']} / {signal['weight']:.2%}",
                  flush=True)
        reports.append(report)
        # If this fold failed selection, the very first evaluation close
        # forces exit even if the residual position is below the 5% threshold.
        forced=np.zeros(len(target),dtype=bool)
        forced[0]=report["status"]!="SIGNALS_SELECTED"
        force_cash_starts.append(forced)
        all_targets.append(target)

    first,last=folds[0][0],folds[-1][1]
    a,b=t.searchsorted([first,last],side="right")
    target=np.concatenate(all_targets)
    if len(target)!=b-a:
        raise RuntimeError("Evaluation folds are not contiguous.")
    prices=data.close.iloc[a:b].to_numpy(dtype=float)
    # One continuous account across folds; same fee-adjusted execution and
    # terminal liquidation as the existing backtest. The normal 5% threshold
    # applies to model changes except that a no-model fold must exit to cash.
    equity,benchmark=_simulate_pipeline(prices,target,np.concatenate(force_cash_starts))
    daily=pd.DataFrame({"strategy":equity,"buy_and_hold":benchmark},
                       index=t[a:b]).resample("1D",closed="right",label="right").last()
    expected=pd.date_range(first+pd.Timedelta(days=1),last,freq="D")
    daily.index = daily.index.as_unit("ns")
    expected = expected.as_unit("ns")
    daily = daily.reindex(expected)

    missing = daily.isna().all(axis=1)
    if (daily.isna().any(axis=1) & ~missing).any():
        raise RuntimeError("Inconsistent portfolio equity data.")

    print(f"Days without price observations: {missing.sum()}")
    daily = daily.ffill().fillna(1.0)
    daily.index.name="day_end_utc"
    sr,sb=_sharpe(daily.strategy),_sharpe(daily.buy_and_hold)
    result={
        "method":"Full expanding walk-forward; all signal selection repeated within each prefix",
        "scope":"original training price file only; development history previously examined",
        "evaluation_start":first.isoformat(),"evaluation_end":last.isoformat(),
        "evaluation_days":len(daily),"number_of_folds":len(folds),
        "folds_with_selected_signals":sum(r["status"]=="SIGNALS_SELECTED" for r in reports),
        "folds_without_plateaus":sum(r["status"]=="NO_QUALIFYING_PLATEAU" for r in reports),
        "folds_with_insufficient_data":sum(r["status"]=="INSUFFICIENT_DATA" for r in reports),
        "unused_final_partial_period_days":int((end-last)/pd.Timedelta(days=1)),
        "strategy_net_sharpe":sr,"buy_and_hold_net_sharpe":sb,
        "sharpe_difference":sr-sb,"test_partition_used":False,
        "decision_scope":"Descriptive historical comparison, not independent confirmation or a formal significance test of profitability.",
        "folds":reports,
    }
    daily.to_csv(output/"full_walk_forward_daily.csv")
    (output/"full_walk_forward_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    plot=pd.concat([pd.DataFrame({"strategy":[1.0],"buy_and_hold":[1.0]},index=[first]),daily])
    fig,ax=plt.subplots(figsize=(12,6))
    ax.plot(plot.index,plot.strategy,label=f"Full research pipeline (Sharpe {sr:.3f})",
            color="#2668b8",linewidth=1.6)
    ax.plot(plot.index,plot.buy_and_hold,label=f"Buy and hold (Sharpe {sb:.3f})",
            color="#ea580c",linewidth=1.6)
    for left,_ in folds[1:]:
        ax.axvline(left,color="grey",linestyle=":",linewidth=.8,alpha=.6)
    ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
    ax.set(title="Full walk-forward — equal-weight selected signals, net of trading costs",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/"full_walk_forward_equity.png",dpi=180)
    plt.close(fig)
    print(f"\nNet annualised Sharpe — strategy: {sr:.4f} | buy and hold: {sb:.4f}",flush=True)
    print(f"Results: {output.resolve()}",flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder",nargs="?")
    args=parser.parse_args()
    run_full_walk_forward(args.run_folder)
