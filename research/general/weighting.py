"""Automatic comparison of fitted and equal forecast weights.

The original forecasting engine is unchanged. Its complete chronological
forecast cache is reused. Weight fitting is a separate execution-stage
operation; decisions never use returns from the period being evaluated.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import copy
import json
import math
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from .engine import run_engine as _equal_engine, _load, _schedule, _write_json, _sha, _digest
from .spec import ExecutionSpec, StrategySpec
from .weight_validation import pbo_from_stats, compare_sharpes, PBO_BLOCKS
from .forecasts import candidate_bank, fixed_representations, forecasts_at
from .execution import targets_from_scores, simulate, daily_equity, sharpe
from research.prices import validate_prices

WINDOW_DAYS=234
GRID_MAX=5151
GRID_DIVISIONS_MAX=100
DAY_NS=86_400_000_000_000
VERSION="weights-2"


def _calibration_execution(execution):
    """Fit at unlevered targets; leverage must not change the weight choice."""
    return replace(execution,exposure_multiplier=1.,long_borrow_apr=None,
                   maintenance_margin=execution.maintenance_margin
                   if execution.position=="long_short" else None)


def _grid(n):
    """Nonnegative weights summing to one, bounded enumerated simplex grid."""
    if n<2 or n>GRID_MAX:
        return None,None
    divisions=next((d for d in range(GRID_DIVISIONS_MAX,0,-1)
                    if math.comb(d+n-1,n-1)<=GRID_MAX),None)
    if divisions is None:
        return None,None
    if divisions==1:
        return np.eye(n,dtype=float),1
    # General compositions: no strategy assumptions. The cap bounds rows.
    def gen(total,count,prefix):
        if count==1:
            yield prefix+[total]
        else:
            for i in range(total+1):
                yield from gen(total-i,count-1,prefix+[i])
    # For very large n the only affordable grid generally has d=1.
    # Avoid recursion depth issues by using combinations of nonzero slots.
    if n>=100:
        from itertools import combinations_with_replacement
        rows=np.zeros((math.comb(divisions+n-1,n-1),n),dtype=float)
        for k,indices in enumerate(combinations_with_replacement(range(n),divisions)):
            for i in indices:
                rows[k,i]+=1./divisions
        return rows,divisions
    return np.asarray(list(gen(divisions,n,[])),dtype=float)/divisions,divisions


def _scores_for_train(history,report,configs,strategy,bank,fold_dir):
    """Reconstruct completed-bar forecasts on their original fitting history."""
    t=pd.DatetimeIndex(history.timestamp).as_unit("ns")
    bars=fixed_representations(history,report["sampling"],configs)
    prior=pd.read_csv(fold_dir/"tested_features.csv",header=[0,1],index_col=0,
                      float_precision="round_trip")
    pt=pd.DatetimeIndex(pd.to_datetime(prior.index,utc=True)).as_unit("ns")
    scores=np.empty((len(t),len(configs)),dtype=float)
    for r in dict.fromkeys(r for r,_ in configs):
        positions=[i for i,(rr,_) in enumerate(configs) if rr==r]
        selected=[configs[i] for i in positions]
        params=[bank[c]["value"] for _,c in selected]
        close=validate_prices(bars[r])
        fitted=forecasts_at(close,strategy,params,pt,"right")
        if not np.allclose(fitted,prior.loc[:,selected].to_numpy(dtype=float),
                           rtol=1e-12,atol=1e-12):
            raise RuntimeError(f"Training forecast reconstruction changed: {r}")
        scores[:,positions]=forecasts_at(close,strategy,params,t,"left")
    valid=np.isfinite(scores).all(axis=1)
    if not valid.any():
        return None
    start=t[np.flatnonzero(valid)[0]].ceil("D")
    end=t[-1].floor("D")
    nd=int((end-start)/pd.Timedelta(days=1))
    if nd<WINDOW_DAYS:
        return None
    idx=(t>start)&(t<=end)
    if idx.sum()<2 or not valid[idx].all():
        raise RuntimeError("Invalid warm-up or missing training forecasts.")
    return t[idx],history.close.to_numpy(dtype=float)[idx],scores[idx],start,nd


def _fit(history,report,configs,strategy,bank,fold_dir,fit_dir,execution,exe):
    """Fit each past window; average its winners, with equal-weight fallback."""
    n=len(configs)
    equal=np.full(n,1./n) if n else np.empty(0)
    record=fit_dir/"weights.json"
    if record.is_file():
        saved=json.loads(record.read_text())
        if saved["configs"]!=[list(x) for x in configs]:
            raise RuntimeError("Cached weight identities changed.")
        w=np.asarray(saved["weights"],dtype=float)
        if w.shape!=(n,) or not np.isfinite(w).all() or (w<0).any() or (n and not np.isclose(w.sum(),1)):
            raise RuntimeError("Invalid cached weights.")
        return w,saved
    fit_dir.mkdir(parents=True,exist_ok=True)
    def finish(w,status,**kw):
        kw.setdefault("pbo",dict(status="NOT_TESTABLE",reason=status,pbo=None))
        result=dict(configs=[list(x) for x in configs],weights=w.tolist(),status=status,**kw)
        _write_json(record,result)
        return w,result
    if n<2:
        return finish(equal,"FEWER_THAN_TWO_SIGNALS")
    prepared=_scores_for_train(history,report,configs,strategy,bank,fold_dir)
    if prepared is None:
        return finish(equal,"INSUFFICIENT_COMPLETE_TRAINING_DAYS")
    grid,divisions=_grid(n)
    if grid is None:
        return finish(equal,"GRID_CAP_EXCEEDED")
    if not exe.is_file():
        if shutil.which("g++") is None:
            raise RuntimeError("Weight training requires g++; in WSL: sudo apt install g++")
        subprocess.run(["g++","-O3","-std=c++17","-fopenmp",
                        str(Path(__file__).with_name("_general_weight_search.cpp")),
                        "-o",str(exe)],check=True)
    times,prices,scores,start,nd=prepared
    if execution.position=="long_cash":
        np.maximum(scores,0.,out=scores)
    # Unique score vectors yield a compact lookup for ordinary binary
    # forecasts; continuous score functions work without special casing.
    patterns,code=np.unique(scores,axis=0,return_inverse=True)
    del scores
    gross=np.r_[1.,prices[1:]/prices[:-1]]
    elapsed=np.r_[0,np.diff(times.asi8)]/float(365*DAY_NS)
    day=(times.asi8-start.value-1)//DAY_NS
    with tempfile.TemporaryDirectory(prefix="general_weight_fit_") as tmp:
        tmp=Path(tmp); binary=tmp/"input.bin"; output=tmp/"windows.csv"
        pbo_path=tmp/"pbo.bin"
        with binary.open("wb") as file:
            np.asarray([len(gross),nd,n,len(patterns),len(grid)],dtype="<i8").tofile(file)
            for a,dtype in ((gross,"<f8"),(elapsed,"<f8"),(day,"<i4"),(code,"<i4"),
                            (patterns,"<f8"),(grid,"<f8")):
                np.asarray(a,dtype=dtype).tofile(file)
        subprocess.run([str(exe.resolve()),str(binary),str(output),str(WINDOW_DAYS),
                        str(execution.cost_per_side),str(execution.position_threshold),
                        str(execution.short_borrow_apr or 0.),str(execution.maintenance_margin or 0.),
                        str(pbo_path)],check=True)
        windows=pd.read_csv(output)
        stats=np.fromfile(pbo_path,dtype="<f8").reshape(len(grid),2*PBO_BLOCKS+2)
    if len(windows)!=nd-WINDOW_DAYS+1:
        raise RuntimeError("Incomplete weight search.")
    pbo=pbo_from_stats(stats,nd,fit_dir)
    col=[f"weight_{i+1}" for i in range(n)]
    valid=windows.tied_grid_points>0
    values=windows.loc[valid,col].to_numpy(dtype=float)
    windows.insert(0,"start_utc",start+pd.to_timedelta(windows.start_day,unit="D"))
    windows.insert(1,"last_day_end_utc",start+pd.to_timedelta(windows.end_day+1,unit="D"))
    windows.to_csv(fit_dir/"weight_windows.csv",index=False)
    if not len(values):
        return finish(equal,"NO_VALID_WEIGHT_WINDOWS",pbo=pbo)
    if not np.isfinite(values).all() or (values<0).any() or not np.allclose(values.sum(axis=1),1.):
        raise RuntimeError("Invalid averaged window winners.")
    w=values.mean(axis=0); w/=w.sum()
    return finish(w,"TRAINED",grid_combinations=len(grid),grid_divisions=divisions,
                  training_days=nd,valid_windows=len(values),total_windows=len(windows),
                  start=start.isoformat(),pbo=pbo)


def _target(scores,position,w):
    if not len(w):
        return np.zeros(len(scores))
    a=np.maximum(scores,0.) if position=="long_cash" else scores
    return np.clip(a@w,0. if position=="long_cash" else -1.,1.)


def _prefer(equal,trained,has_fitted_comparison):
    """Use fitted policy only with positive, statistically significant improvement."""
    if not equal.index.equals(trained.index):
        raise RuntimeError("Misaligned paired equity histories.")
    test=compare_sharpes(equal,trained,has_fitted_comparison)
    e,t=(sharpe(equal),sharpe(trained)) if has_fitted_comparison and len(equal)>=2 else (None,None)
    return ("trained" if test["significant_improvement"] else "equal"),e,t,test


def _compare_and_execute(data,strategy,execution,stage,base,dev_decision,dev_test,*,cutoff,timestamp_unit):
    """Fit on each prefix; evaluate both policies, choose using earlier folds."""
    base=Path(base)
    root=base.parent.parent
    meta=json.loads((base/"summary.json").read_text())
    calibration=_calibration_execution(execution)
    fit_key=_digest(dict(version=VERSION,policy=asdict(calibration),
                         window=WINDOW_DAYS,grid_max=GRID_MAX,grid_max_divisions=GRID_DIVISIONS_MAX,
                         py=_sha(__file__),validation_py=_sha(Path(__file__).with_name("weight_validation.py")),
                         cpp=_sha(Path(__file__).with_name("_general_weight_search.cpp"))))[:16]
    fit_root=root/"weight_training"/fit_key
    fit_root.mkdir(parents=True,exist_ok=True)
    execution_key=_digest(dict(policy=asdict(execution),dev_decision=dev_decision,dev_test=dev_test,
                               execution_code=_sha(Path(__file__).with_name("execution.py"))))[:16]
    out=fit_root/"execution"/execution_key
    # Forecast/fit identity contains the data, source, strategy and execution
    # settings. Reuse an already complete result when present.
    if (out/"summary.json").is_file() and all((out/f).is_file() for f in
            ("daily.csv","equity.png","weight_comparison_daily.csv","weight_decisions.csv")):
        print(f"Reused weight comparison: {out.resolve()}",flush=True)
        return out
    train,test_prices,boundary,_,_=_load(data,stage,cutoff,timestamp_unit)
    folds=_schedule(train,test_prices,stage)
    n_train=len(train)
    prices=train if test_prices is None else pd.concat([train,test_prices],ignore_index=True)
    del train,test_prices
    t=pd.DatetimeIndex(prices.timestamp).as_unit("ns")
    bank=candidate_bank(strategy)
    reports=copy.deepcopy(meta["folds"])
    if len(folds)!=len(reports):
        raise RuntimeError("Weight comparison dates differ from forecast cache.")
    equal_targets=[]; trained_targets=[]; forced=[]; fits=[]; lengths=[]
    with tempfile.TemporaryDirectory(prefix="general_weight_worker_") as tmp:
        exe=Path(tmp)/"search"
        for i,((left,right),report) in enumerate(zip(folds,reports),1):
            a,b=t.searchsorted([left,right],side="right")
            fit_end=n_train if stage=="holdout" and i==1 else a
            if (report["evaluation_start"]!=left.isoformat() or report["evaluation_end"]!=right.isoformat()
                or report["last_training_close"]!=t[fit_end-1].isoformat()):
                raise RuntimeError("Weight fit boundary differs from forecast selection.")
            configs=[(s["representation"],s["candidate_id"]) for s in report["selected_signals"]]
            fold_dir=root/"forecasts"/f"fold_{i:02d}"
            score_file=fold_dir/"evaluation_scores.npy"
            if report["scores_sha256"]!=_sha(score_file):
                raise RuntimeError("Cached evaluation scores changed.")
            scores=np.load(score_file,allow_pickle=False)
            if scores.shape!=(b-a,len(configs)):
                raise RuntimeError("Weight comparison forecast dimensions changed.")
            et=targets_from_scores(scores,execution.position)
            w,fit=_fit(prices.iloc[:fit_end],report,configs,strategy,bank,fold_dir,
                       fit_root/f"fold_{i:02d}",calibration,exe)
            tt=_target(scores,execution.position,w) if fit["status"]=="TRAINED" else et.copy()
            pbo_pct=fit["pbo"].get("pbo_pct")
            pbo_label="not testable" if pbo_pct is None else f"{pbo_pct:.2f}%"
            print(f"  Weight fold {i}/{len(folds)}: {fit['status']} {w.tolist()} | PBO: {pbo_label}",flush=True)
            equal_targets.append(et); trained_targets.append(tt); fits.append(fit); lengths.append(b-a)
            f=np.zeros(b-a,dtype=bool); f[0]=not configs; forced.append(f)
    first,last=folds[0][0],folds[-1][1]
    a,b=t.searchsorted([first,last],side="right")
    et=np.concatenate(equal_targets); tt=np.concatenate(trained_targets); force=np.concatenate(forced)
    def replay(target,policy):
        eq,bh,detail=simulate(t[a:b],prices.close.iloc[a:b],target,force,policy)
        daily,missing=daily_equity(t[a:b],eq,bh,first,last)
        return daily,detail,missing
    # Unlevered shadow paths are continuous through fold boundaries.
    # Their prefix equity is causal; the final liquidation occurs only at
    # the end of the evaluation, not at each boundary.
    equal,_,_=replay(et,calibration)
    trained,_,_=replay(tt,calibration)
    recorded=pd.read_csv(base/"daily.csv",index_col="day_end_utc",parse_dates=True)
    recorded.index=pd.to_datetime(recorded.index,utc=True).as_unit("ns")
    if (not equal.index.equals(recorded.index) or
        not np.allclose(equal.strategy,recorded.strategy,rtol=1e-11,atol=1e-12)):
        raise RuntimeError("Equal-weight replay does not reproduce the original.")
    chosen=[]; decisions=[]
    offset=0
    had_fit=False
    for i,((left,right),report,fit,n) in enumerate(zip(folds,reports,fits,lengths),1):
        if stage=="holdout":
            preference=dev_decision
            e=tr=None
            test=dev_test
        else:
            ix=equal.index<=left
            preference,e,tr,test=_prefer(equal.strategy.loc[ix],trained.strategy.loc[ix],had_fit)
        mode=preference if fit["status"]=="TRAINED" else "equal"
        chosen.append((tt if mode=="trained" else et)[offset:offset+n])
        offset+=n
        record=dict(fold=i,evaluation_start=left.isoformat(),evaluation_end=right.isoformat(),
                    preference=preference,applied=mode,fit_status=fit["status"],
                    prior_equal_sharpe=e,prior_trained_sharpe=tr,
                    training_pbo_pct=fit["pbo"].get("pbo_pct"),
                    prior_p_value=test["p_value"],prior_lower_95_bound=test["lower_95_bound"],
                    prior_block_days=test["block_days"],
                    prior_significance=test,pbo=fit["pbo"],
                    trained_weights=fit["weights"])
        decisions.append(record)
        report["weight_policy"]=record
        w=fit["weights"] if mode=="trained" else [s["weight"] for s in report["selected_signals"]]
        for s,weight in zip(report["selected_signals"],w):
            s["equal_weight"]=s["weight"]; s["weight"]=float(weight)
        had_fit|=fit["status"]=="TRAINED"
    if stage=="development":
        preferred,_,_,development_test=_prefer(equal.strategy,trained.strategy,had_fit)
    else:
        preferred,development_test=dev_decision,dev_test
    # Actual deployed policy is conditional on prior development data.
    actual,details,missing=replay(np.concatenate(chosen),execution)
    out.mkdir(parents=True,exist_ok=True)
    actual.to_csv(out/"daily.csv")
    comparison=pd.DataFrame(dict(adaptive=actual.strategy,equal=equal.strategy,
                                 trained=trained.strategy,buy_and_hold=actual.buy_and_hold))
    comparison.to_csv(out/"weight_comparison_daily.csv")
    pd.DataFrame(decisions).to_csv(out/"weight_decisions.csv",index=False)
    sr,sb=sharpe(actual.strategy),sharpe(actual.buy_and_hold)
    result=dict(meta,execution=asdict(execution),execution_details=details,
                strategy_net_sharpe=sr,buy_and_hold_net_sharpe=sb,
                strategy_cumulative_return_pct=float(100*(actual.strategy.iloc[-1]-1)),
                buy_and_hold_cumulative_return_pct=float(100*(actual.buy_and_hold.iloc[-1]-1)),
                days_without_observations=missing,folds=reports,
                weight_training=dict(window_days=WINDOW_DAYS,grid_max=GRID_MAX,
                     development_preference=preferred,
                     development_significance=development_test,
                     equal_net_sharpe=sharpe(equal.strategy),trained_net_sharpe=sharpe(trained.strategy),
                     equal_return_pct=float(100*(equal.strategy.iloc[-1]-1)),
                     trained_return_pct=float(100*(trained.strategy.iloc[-1]-1)),
                     shadow_execution=asdict(calibration),decisions=decisions,
                     decision_rule="Positive improvement in paired net Sharpe, one-sided studentized circular block bootstrap p < 0.05 and positive lower 95% bound. Equal otherwise. PBO diagnostic only.",
                     fit_directory=str(fit_root.resolve()),
                     note="Shadow portfolios unlevered. Development choices use completed earlier folds only. Holdout preference fixed using development. Each bootstrap p-value is nominal; repeated decisions are not a single jointly controlled test."))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fmt=lambda x:"undefined" if x is None else f"{x:.3f}"
    plot=pd.concat([pd.DataFrame({c:[1.] for c in comparison},index=[first]),comparison])
    fig,ax=plt.subplots(figsize=(12,6))
    for col,label,color in (
        ("adaptive",f"Selected weights (Sharpe {fmt(sr)})","#2668b8"),
        ("equal",f"Equal weights, unlevered ({fmt(sharpe(equal.strategy))})","#16a34a"),
        ("trained",f"Trained weights, unlevered ({fmt(sharpe(trained.strategy))})","#9333ea"),
        ("buy_and_hold",f"Buy and hold ({fmt(sb)})","#ea580c")):
        ax.plot(plot.index,plot[col],label=label,color=color)
    for left,_ in folds[1:]:
        ax.axvline(left,color="grey",linestyle=":",linewidth=.8,alpha=.6)
    ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
    ax.set(title=f"{stage.capitalize()} — weight-training comparison, net of modeled costs",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/"equity.png",dpi=180); plt.close(fig)
    _write_json(out/"summary.json",result)
    print(f"Equal: {fmt(sharpe(equal.strategy))} | Trained: {fmt(sharpe(trained.strategy))} | Applied: {fmt(sr)}",flush=True)
    p=development_test["p_value"]
    p_label="not testable" if p is None else f"{p:.4f}"
    print(f"Weight policy: {preferred} | Development p-value: {p_label} | Results: {out.resolve()}",flush=True)
    return out


def run_engine(data,strategy:StrategySpec,execution:ExecutionSpec|None=None,*,stage="development",
               output_dir="results",cutoff=None,timestamp_unit=None,reuse_legacy=False,weight_training=True):
    """Default: compare conditional trained weights and equal weights."""
    execution=execution or ExecutionSpec()
    if stage not in ("development","holdout"):
        raise ValueError("Invalid stage.")
    if reuse_legacy or not weight_training:
        if reuse_legacy and weight_training:
            print("Legacy caches contain only combined targets; using equal weights.",flush=True)
        return _equal_engine(data,strategy,execution,stage=stage,output_dir=output_dir,
                             cutoff=cutoff,timestamp_unit=timestamp_unit,reuse_legacy=reuse_legacy)
    calibration=_calibration_execution(execution)
    dev_decision=None
    dev_test=None
    if stage=="holdout":
        # Complete the policy choice BEFORE opening the holdout partition.
        dev=run_engine(data,strategy,calibration,stage="development",output_dir=output_dir,
                       cutoff=cutoff,timestamp_unit=timestamp_unit)
        dev_weights=json.loads((dev/"summary.json").read_text())["weight_training"]
        dev_decision=dev_weights["development_preference"]
        dev_test=dev_weights["development_significance"]
    base=_equal_engine(data,strategy,calibration,stage=stage,output_dir=output_dir,
                       cutoff=cutoff,timestamp_unit=timestamp_unit,reuse_legacy=False)
    return _compare_and_execute(data,strategy,execution,stage,base,dev_decision,dev_test,
                                cutoff=cutoff,timestamp_unit=timestamp_unit)
