"""Chronological research and evaluation for a supplied directional strategy."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib
import inspect
import json

import numpy as np
import pandas as pd

from research import cusum, sampling
from research.data import load_data, split_dataset
from . import protocol as p
from .forecasts import candidate_bank, event_matrix, evaluation_scores, reference_specification
from .predictive import complete_events, test, planned_horizons
from .selection import identify_plateaus, cluster
from .execution import targets_from_scores, simulate, daily_equity, sharpe
from .spec import StrategySpec, ExecutionSpec


def _write_json(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _data_digest(data):
    h=hashlib.sha256()
    h.update(str(list(data.columns)).encode())
    h.update(pd.util.hash_pandas_object(data,index=False).to_numpy().tobytes())
    return h.hexdigest()


def _load_partition(path,meta):
    cols={"timestamp","close","volume","quote_volume","trade_count"}
    data=load_data(pd.read_csv(path,usecols=lambda c:c in cols))
    t=pd.DatetimeIndex(data.timestamp).as_unit("ns")
    if len(data)!=meta["rows"] or t[0]!=pd.Timestamp(meta["start"]) or t[-1]!=pd.Timestamp(meta["end"]):
        raise ValueError(f"{path.name} differs from its original recorded partition.")
    return data


def _load(source,stage,cutoff,timestamp_unit):
    folder=None
    if isinstance(source,(str,Path)) and Path(source).is_dir():
        folder=Path(source)
        summary=json.loads((folder/"summary.json").read_text())
        boundary=pd.Timestamp(summary["training"]["exclusive_cutoff"])
        if cutoff is not None and pd.to_datetime(cutoff,utc=True)!=boundary:
            raise ValueError("An existing run's cutoff cannot be changed.")
        train=_load_partition(folder/"train.csv",summary["training"])
        test_prices=_load_partition(folder/"test.csv",summary["holdout"]) if stage=="holdout" else None
        identity={"train_sha256":_sha(folder/"train.csv")}
        if stage=="holdout":
            identity["test_sha256"]=_sha(folder/"test.csv")
    else:
        raw=load_data(source,timestamp_unit=timestamp_unit)
        train,test_prices,boundary=split_dataset(raw,cutoff=cutoff)
        del raw
        identity={"train_hash":_data_digest(train)}
        if stage=="holdout":
            identity["test_hash"]=_data_digest(test_prices)
        else:
            test_prices=None
    if train.timestamp.iloc[-1]>=boundary:
        raise ValueError("Training cutoff violated.")
    for frame in (train,test_prices):
        if frame is not None:
            v=pd.to_numeric(frame.close,errors="raise").to_numpy(dtype=float)
            if not np.isfinite(v).all() or (v<=0).any():
                raise ValueError("All close prices must be finite and positive.")
    if test_prices is not None:
        if test_prices.timestamp.iloc[0]<boundary or list(train.columns)!=list(test_prices.columns):
            raise ValueError("Test cutoff or price schema violated.")
    identity["cutoff"]=boundary.isoformat()
    return train,test_prices,boundary,identity,folder


def _schedule(train,test_prices,stage):
    if stage=="development":
        first=train.timestamp.iloc[0].ceil("D")+pd.DateOffset(years=p.INITIAL_YEARS)
        end=train.timestamp.iloc[-1].floor("D")
    else:
        first=test_prices.timestamp.iloc[0].ceil("D")
        end=test_prices.timestamp.iloc[-1].floor("D")
    folds=[]
    left=first
    while left<end:
        right=first+pd.DateOffset(months=(len(folds)+1)*p.EVAL_MONTHS)
        if right>end:
            if stage=="development":
                break
            right=end
        folds.append((left,right))
        left=right
    if not folds:
        raise ValueError("Insufficient history for a complete evaluation period.")
    return folds


def _screen(train,spec,bank,out):
    ranking,bars=sampling.rank_sampling(
        train,frequencies=spec.frequencies,calibration_fraction=p.CALIBRATION_FRACTION,
        adaptive_days=p.ADAPTIVE_DAYS,return_bars=True)
    ranking.to_csv(out/"sampling_ranking.csv",index=False)
    info=dict(sampling=ranking.attrs,status="INSUFFICIENT_DATA",
              observations=0,family_p=None,selected_signals=[],plateaus=0,reason=None)
    print("  Sampling:",ranking.attrs["selected_methods"],flush=True)
    events=cusum.generate_events(train,span=p.CUSUM_SPAN,threshold=p.CUSUM_THRESHOLD,
        start=ranking.attrs["calibration_end"],end=ranking.attrs["evaluation_end"])
    if events.empty or not bars:
        info["reason"]="No common events or available sampling representations."
        return info,[],None
    X=complete_events(train,event_matrix(bars,events,spec,bank))
    ref_spec,ref_map=reference_specification(spec,bank)
    if ref_spec is not None:
        ref_bank=candidate_bank(ref_spec)
        reference=event_matrix(bars,events,ref_spec,ref_bank)
        X=X.loc[X.index.intersection(reference.index)]
        reference=reference.loc[X.index]
    del bars,events
    info["observations"]=len(X)
    if X.empty:
        info["reason"]="No events with all forecasts and all four future returns known before cutoff."
        return info,[],None
    ndays=int((X.index[-1].normalize()-X.index[0].normalize()).days)+1
    info["event_calendar_days"]=ndays
    if ndays<4*max(p.HORIZONS):
        info["reason"]="Insufficient event calendar days for existing 180-day block test."
        return info,[],None
    valid=X.nunique(axis=0)>1
    info["untestable_constant_signals"]=int((~valid).sum())
    info["unavailable_representations"]=[r for r in spec.frequencies
        if ranking.attrs["selected_methods"].get(r) is None]
    Xtest=X.loc[:,valid]
    if Xtest.shape[1]==0:
        info["reason"]="Every available forecast is constant."
        return info,[],None
    comparisons=sum(len(planned_horizons(bank[cid])) for _,cid in Xtest.columns)
    print(f"  Testing {comparisons:,} comparisons on {len(Xtest):,} events...",flush=True)
    try:
        results,tested=test(train,Xtest,bank)
    except ValueError as exc:
        if str(exc) in ("Insufficient history for block bootstrap.","Degenerate bootstrap variance."):
            info["reason"]=str(exc)
            return info,[],None
        raise
    if not tested.equals(Xtest.index):
        raise RuntimeError("Predictive test event dates changed.")
    full=pd.DataFrame(
        [(r,cid,h) for r in spec.frequencies for cid,param in bank.items()
         for h in planned_horizons(param)],
        columns=["representation","parameter","return_horizon_days"])
    all_results=full.merge(results,how="left",
        on=["representation","parameter","return_horizon_days"],validate="one_to_one")
    all_results["status"]=np.where(all_results.adjusted_p.isna(),"UNTESTABLE","TESTED")
    if spec.parameter_allowed is not None:
        allowed = np.asarray([
            spec.parameter_allowed(r, bank[cid]["value"])
            for r, cid in zip(all_results.representation, all_results.parameter)
        ], dtype=bool)
        all_results.loc[~allowed, "status"] = "INELIGIBLE_PARAMETER"
    all_results["adjusted_p"]=all_results.adjusted_p.fillna(1.0)
    all_results["sweep"]=all_results.parameter.map(lambda k:bank[k]["sweep"])
    all_results["parameter_label"]=all_results.parameter.map(lambda k:bank[k]["label"])
    all_results["parameter_coordinate"]=all_results.parameter.map(lambda k:bank[k]["coordinate"])
    all_results["eligible"]=(all_results.adjusted_p<p.ALPHA)&(all_results.effect_pct>0)
    if ref_spec is not None:
        # The reference is evaluated on the same common events, within the
        # same training prefix; do not filter the modified search beforehand.
        R=reference.loc[:,reference.nunique(axis=0)>1]
        ref_results=pd.DataFrame(columns=["representation","parameter","return_horizon_days",
                                          "effect_pct","adjusted_p"])
        info["reference_family_p"]=None
        info["reference_comparisons_tested"]=0
        if R.shape[1]:
            print(f"  Checking {R.shape[1]*len(p.HORIZONS):,} original-forecast comparisons on the same events...",flush=True)
            try:
                ref_results,ref_events=test(train,R)
            except ValueError as exc:
                if str(exc) not in ("Insufficient history for block bootstrap.","Degenerate bootstrap variance."):
                    raise
                info["reference_reason"]=str(exc)
            else:
                if not ref_events.equals(Xtest.index):
                    raise RuntimeError("Reference and modified forecasts used different events.")
                info["reference_family_p"]=float(ref_results.attrs["family_p"])
                info["reference_comparisons_tested"]=int(ref_results.attrs["comparisons"])
        else:
            info["reference_reason"]="Every available reference forecast is constant."
        ref_results=ref_results.copy()
        ref_results["parameter_label"]=ref_results.parameter.map(lambda k:ref_bank[k]["label"])
        ref_results.to_csv(out/"reference_predictive_power_results.csv",index=False)
        gate=ref_results[["representation","parameter","return_horizon_days","effect_pct","adjusted_p"]].rename(
            columns={"parameter":"reference_id","effect_pct":"reference_effect_pct",
                     "adjusted_p":"reference_adjusted_p"})
        all_results["reference_id"]=all_results.parameter.map(ref_map)
        all_results=all_results.merge(gate,how="left",
            on=["representation","reference_id","return_horizon_days"],validate="many_to_one")
        all_results["reference_adjusted_p"]=all_results.reference_adjusted_p.fillna(1.0)
        all_results["reference_passed"]=(all_results.reference_adjusted_p<p.ALPHA)&(all_results.reference_effect_pct>0)
        all_results["eligible"] &= all_results.reference_passed
        info["jointly_eligible_comparisons"]=int(all_results.eligible.sum())
    all_results.to_csv(out/"predictive_power_results.csv",index=False)
    Xtest.to_csv(out/"tested_features.csv")
    plateaus=identify_plateaus(all_results,spec,bank)
    reps,members,corr=cluster(plateaus,Xtest,bank,spec.frequencies)
    pd.DataFrame(plateaus,columns=["representation","return_horizon_days","sweep",
        "first_parameter","last_parameter","significant_grid_points",
        "midpoint_coordinate","selected_parameter","candidate_id"]).to_csv(out/"plateaus.csv",index=False)
    pd.DataFrame(members,columns=["group","representation","candidate_id","sweep",
        "parameter","representative"]).to_csv(out/"signal_groups.csv",index=False)
    if not corr.empty:
        corr.to_csv(out/"signal_correlations.csv")
    info.update(status="SIGNALS_SELECTED" if reps else "NO_QUALIFYING_PLATEAU",
        reason=None if reps else "No three consecutive eligible significantly positive parameter settings.",
        family_p=float(results.attrs["family_p"]),observations=int(results.attrs["observations"]),
        comparisons_tested=int(results.attrs["comparisons"]),plateaus=len(plateaus),
        selected_signals=[dict(representation=r,candidate_id=cid,sweep=bank[cid]["sweep"],
            parameter=bank[cid]["label"],matched_return_horizon_days=bank[cid]["horizon"],weight=1/len(reps),
            sampling_method=ranking.attrs["selected_methods"][r]) for r,cid in reps])
    return info,reps,Xtest.loc[:,reps] if reps else None


def _strategy_identity(spec):
    # File hash captures edits to local helper functions in the same source
    # file. The caller must increment version for other external dependencies.
    file=inspect.getsourcefile(spec.forecast)
    if not file or not Path(file).is_file():
        raise ValueError("Define forecasts in a Python source file for reproducible caching.")
    callbacks={}
    for name in ("forecast_at","reference_forecast","parameter_allowed"):
        fn=getattr(spec,name)
        if fn is not None:
            location=inspect.getsourcefile(fn)
            if not location or not Path(location).is_file():
                raise ValueError(f"{name} must be defined in a Python source file.")
            callbacks[name]={"name":fn.__qualname__,"sha256":_sha(location)}
    return {"name":spec.name,"version":spec.version,"forecast":spec.forecast.__qualname__,
            "source_sha256":_sha(file),"callbacks":callbacks,
            "frequencies":list(spec.frequencies),
            "sweeps":[dict(name=s.name,values=repr(s.values),coordinates=list(s.coordinates),
            labels=list(s.labels),return_horizon_days=s.return_horizon_days,
            reference_values=repr(s.reference_values)) for s in spec.sweeps]}


def _research_code_identity():
    base=Path(__file__).parent
    core=base.parent
    files=[base/f"{name}.py" for name in ("engine","forecasts","predictive","selection","protocol","spec","legacy")]
    files.extend(core/f"{name}.py" for name in ("sampling","cusum","predictive_power","prices","data"))
    return {f"{x.parent.name}/{x.name}":_sha(x) for x in files}


def run_engine(data, strategy:StrategySpec, execution:ExecutionSpec|None=None, *,
               stage="development",output_dir="results",cutoff=None,
               timestamp_unit=None,reuse_legacy=False):
    """Select forecasts using the frozen research protocol; execute separately.

    For an existing split directory development never opens test.csv. For new
    raw data the initial 80/20 split fixes the holdout before research. Existing
    legacy binary Donchian target arrays can be replayed without any refitting.
    """
    if stage not in ("development","holdout"):
        raise ValueError("stage must be development or holdout.")
    execution=execution or ExecutionSpec()
    train,test_prices,boundary,identity,source=_load(data,stage,cutoff,timestamp_unit)
    folds=_schedule(train,test_prices,stage)
    n_train=len(train)
    prices=train if test_prices is None else pd.concat([train,test_prices],ignore_index=True)
    del train,test_prices
    t=pd.DatetimeIndex(prices.timestamp).as_unit("ns")
    if not t.is_monotonic_increasing or t.has_duplicates:
        raise ValueError("Invalid combined price timestamps.")
    bank=candidate_bank(strategy)
    manifest=dict(data=identity,strategy=_strategy_identity(strategy),protocol=p.manifest(strategy.frequencies),
                  code=_research_code_identity(),stage=stage,
                  software=dict(numpy=np.__version__,pandas=pd.__version__),
                  legacy_replay=bool(reuse_legacy))
    if reuse_legacy:
        from .legacy import verified_legacy
        legacy_dir,legacy_identity=verified_legacy(source,strategy,stage)
        manifest["legacy"]=legacy_identity
    root=Path(output_dir)/("general_"+_digest(manifest)[:20])/stage
    forecast_dir=root/"forecasts"
    forecast_dir.mkdir(parents=True,exist_ok=True)
    _write_json(root/"method.json",manifest)
    print(f"{len(folds)} chronological folds; {len(bank)} parameter settings.",flush=True)
    if stage=="development":
        print("Development uses the training partition only.",flush=True)
    else:
        print("Holdout is evaluated chronologically. Previously inspected data is not fresh confirmation.",flush=True)
    all_targets=[]
    forced=[]
    reports=[]
    for i,(left,right) in enumerate(folds,1):
        a,b=t.searchsorted([left,right],side="right")
        fit_end=n_train if stage=="holdout" and i==1 else a
        if fit_end<=0 or fit_end>a or b-a<2:
            raise ValueError("Insufficient prices or invalid fit/evaluation boundary.")
        eval_times=t[a:b]
        bounds=dict(fold=i,evaluation_start=left.isoformat(),evaluation_end=right.isoformat(),
                    last_training_close=t[fit_end-1].isoformat(),training_rows=int(fit_end))
        print(f"Fold {i}/{len(folds)} | fit through {t[fit_end-1]} | evaluate to {right.date()}",flush=True)
        if reuse_legacy:
            from .legacy import legacy_target
            report,target=legacy_target(legacy_dir,i,bounds,len(eval_times),execution.position,stage)
            print("  Reused original binary forecasts.",flush=True)
        else:
            fold_dir=forecast_dir/f"fold_{i:02d}"
            fold_dir.mkdir(exist_ok=True)
            record=fold_dir/"fold_summary.json"
            cache=fold_dir/"evaluation_scores.npy"
            if record.exists():
                report=json.loads(record.read_text())
                if any(report.get(k)!=v for k,v in bounds.items()):
                    raise RuntimeError("Cached forecast boundaries differ.")
                scores=np.load(cache,allow_pickle=False)
                if report.get("scores_sha256")!=_sha(cache):
                    raise RuntimeError("Cached forecast file changed.")
                print("  Reused cached forecasts.",flush=True)
            else:
                report,reps,prior=_screen(prices.iloc[:fit_end],strategy,bank,fold_dir)
                # Evaluation prices enter only after selection; the forecast
                # function must be causal and evaluation uses strictly prior bars.
                scores=evaluation_scores(prices.iloc[:b],eval_times,reps,report,prior,strategy,bank)
                np.save(cache,scores,allow_pickle=False)
                report.update(bounds,scores_sha256=_sha(cache))
                _write_json(record,report)
            if scores.shape!=(len(eval_times),len(report["selected_signals"])):
                raise RuntimeError("Invalid forecast-cache dimensions.")
            target=targets_from_scores(scores,execution.position)
        f=np.zeros(len(target),dtype=bool)
        f[0]=report["status"]!="SIGNALS_SELECTED"
        forced.append(f)
        all_targets.append(target)
        reports.append(report)
        print(f"  {report['status']}: {len(report['selected_signals'])} signals.",flush=True)
        for signal in report["selected_signals"]:
            print(f"    {signal['representation']} / {signal.get('parameter',signal.get('lookback'))} / {signal['weight']:.2%}",flush=True)
    first,last=folds[0][0],folds[-1][1]
    a,b=t.searchsorted([first,last],side="right")
    target=np.concatenate(all_targets)
    if len(target)!=b-a:
        raise RuntimeError("Fold evaluations are not contiguous.")
    eq,bh,details=simulate(t[a:b],prices.close.iloc[a:b],target,np.concatenate(forced),execution)
    daily,missing=daily_equity(t[a:b],eq,bh,first,last)
    policy=asdict(execution)
    policy_id=_digest(dict(policy=policy,execution_code=_sha(Path(__file__).with_name("execution.py"))))[:16]
    out=root/"execution"/policy_id
    out.mkdir(parents=True,exist_ok=True)
    sr,sb=sharpe(daily.strategy),sharpe(daily.buy_and_hold)
    result=dict(stage=stage,strategy=strategy.name,execution=policy,reused_legacy=reuse_legacy,
        original_cutoff=boundary.isoformat(),evaluation_start=first.isoformat(),
        evaluation_end=last.isoformat(),number_of_folds=len(folds),evaluation_days=len(daily),
        days_without_observations=missing,strategy_net_sharpe=sr,buy_and_hold_net_sharpe=sb,
        strategy_cumulative_return_pct=float(100*(daily.strategy.iloc[-1]-1)),
        buy_and_hold_cumulative_return_pct=float(100*(daily.buy_and_hold.iloc[-1]-1)),
        execution_details=details,folds=reports,
        note="Historical diagnostic. Forecast selection is independent of execution. A previously viewed holdout is not fresh confirmation.")
    daily.to_csv(out/"daily.csv")
    _write_json(out/"summary.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot=pd.concat([pd.DataFrame({"strategy":[1.],"buy_and_hold":[1.]},index=[first]),daily])
    fig,ax=plt.subplots(figsize=(12,6))
    fmt=lambda x:"undefined" if x is None else f"{x:.3f}"
    ax.plot(plot.index,plot.strategy,label=f"Strategy ({execution.position}, Sharpe {fmt(sr)})",color="#2668b8")
    ax.plot(plot.index,plot.buy_and_hold,label=f"Buy and hold (Sharpe {fmt(sb)})",color="#ea580c")
    for left,_ in folds[1:]:
        ax.axvline(left,color="grey",linestyle=":",linewidth=.8,alpha=.6)
    ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
    ax.set(title=f"{stage.capitalize()} — {strategy.name}, net of modeled costs",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"equity.png",dpi=180)
    plt.close(fig)
    print(f"Net Sharpe: strategy {fmt(sr)} | buy and hold {fmt(sb)}",flush=True)
    print(f"Results: {out.resolve()}",flush=True)
    return out
