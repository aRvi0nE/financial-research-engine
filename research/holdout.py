"""Chronological evaluation of the frozen full research engine on test.csv.

Run in the existing project:
    python -m research.holdout [results/run-folder]

The first model uses only train.csv. Subsequent six-month updates may use
earlier test observations, but never observations after their update date.
This is the original, non-decaying variant; no parameters are tuned here.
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

from research import full_walk_forward as fw
from research.correlation import latest_run
from research.data import load_data

VERSION="1.0"


def _read_partition(path,meta):
    cols={"timestamp","close","volume","quote_volume","trade_count"}
    data=load_data(pd.read_csv(path,usecols=lambda c:c in cols))
    t=pd.DatetimeIndex(data.timestamp).as_unit("ns")
    if len(data)!=meta["rows"] or t[0]!=pd.Timestamp(meta["start"]) or t[-1]!=pd.Timestamp(meta["end"]):
        raise ValueError(f"{path.name} differs from its original recorded partition.")
    return data


def _check_frozen(folder,summary):
    # Reuse the exact already-tested rule implementation, not its selected
    # configurations, predictive-power results or fitted weights.
    if fw.STRATEGY is not fw.donchian_signal or summary["strategy"]!=fw.STRATEGY.__name__:
        raise ValueError("This frozen protocol requires the existing Donchian strategy.")
    if (fw.INITIAL_YEARS!=4 or fw.EVAL_MONTHS!=6 or fw.MIN_PLATEAU!=3
        or fw.CORRELATION!=0.80 or fw.CALIBRATION_FRACTION!=0.20
        or fw.ADAPTIVE_DAYS!=30 or fw.CUSUM_SPAN!=100 or fw.CUSUM_THRESHOLD!=1.0
        or tuple(fw.HORIZONS)!=(1,7,30,90) or fw.N_BOOT!=4999
        or fw.RANDOM_STATE!=42 or fw.ALPHA!=0.05 or fw.COST!=0.00105
        or fw.POSITION_THRESHOLD!=0.05 or tuple(fw.FREQUENCIES)!=("1min","5min","15min","1h","4h")
        or tuple(fw.sampling.DEFAULT_FREQUENCIES)!=tuple(fw.FREQUENCIES)):
        raise ValueError("Current research settings differ from frozen settings.")
    frozen=json.loads((folder/"full_walk_forward"/"method.json").read_text())
    parameters=fw.grid()
    checks={
        "version":fw.VERSION,"training_run":folder.name,
        "parameters":list(parameters),"initial_years":fw.INITIAL_YEARS,
        "evaluation_months":fw.EVAL_MONTHS,"plateau_min_points":fw.MIN_PLATEAU,
        "absolute_correlation_threshold":fw.CORRELATION,"frequencies":list(fw.FREQUENCIES),
        "horizons":list(fw.HORIZONS),"bootstrap_draws":fw.N_BOOT,"bootstrap_seed":fw.RANDOM_STATE,
        "bootstrap_block_days":2*max(fw.HORIZONS),"cost_per_side":fw.COST,
        "position_change_threshold":fw.POSITION_THRESHOLD,"alpha":fw.ALPHA,
        "no_model_rule":"force cash at first evaluation close, including sub-threshold exposure",
    }
    if any(frozen.get(k)!=v for k,v in checks.items()):
        raise ValueError("Method does not match the previous full walk-forward manifest.")
    stat=(folder/"train.csv").stat()
    if frozen.get("source_bytes")!=stat.st_size or frozen.get("source_mtime_ns")!=stat.st_mtime_ns:
        raise ValueError("The original training file has changed since full walk-forward.")
    return parameters,checks


def _schedule(start,end):
    """Fixed six-calendar-month updates, retain the final partial period."""
    folds=[]
    left=start
    while left<end:
        right=min(start+pd.DateOffset(months=(len(folds)+1)*fw.EVAL_MONTHS),end)
        folds.append((left,right))
        left=right
    if not folds:
        raise ValueError("No complete UTC calendar days in test partition.")
    return folds


def run_holdout(run_folder=None):
    folder=latest_run() if run_folder is None else Path(run_folder)
    summary=json.loads((folder/"summary.json").read_text())
    parameters,checks=_check_frozen(folder,summary)
    train=_read_partition(folder/"train.csv",summary["training"])
    test=_read_partition(folder/"test.csv",summary["holdout"])
    cutoff=pd.Timestamp(summary["training"]["exclusive_cutoff"])
    if train.timestamp.iloc[-1]>=cutoff or test.timestamp.iloc[0]<cutoff:
        raise ValueError("The original train/test cutoff has been violated.")
    if list(train.columns)!=list(test.columns):
        raise ValueError("Training and test price schemas differ.")
    n_train=len(train)
    # Anchor the test schedule to its first complete UTC day. The first
    # model is nevertheless fitted exclusively to the original train.csv.
    first=test.timestamp.iloc[0].ceil("D")
    end=test.timestamp.iloc[-1].floor("D")
    folds=_schedule(first,end)
    data=pd.concat([train,test],ignore_index=True)
    del train,test
    t=pd.DatetimeIndex(data.timestamp).as_unit("ns")
    if not t.is_monotonic_increasing or t.has_duplicates:
        raise ValueError("Combined price timestamps are not strictly chronological.")
    output=folder/"holdout"
    output.mkdir(exist_ok=True)
    stat=(folder/"test.csv").stat()
    manifest={
        "version":VERSION,"frozen_method":checks,
        "test_bytes":stat.st_size,"test_mtime_ns":stat.st_mtime_ns,
        "original_cutoff":cutoff.isoformat(),"evaluation_start":first.isoformat(),
        "evaluation_end":end.isoformat(),
        "schedule":"six months from first complete holdout UTC day; retain final partial period",
        "first_fit":"original train.csv only; later fits use only closes at or before update date",
        "test_previous_exposure":True,"signal_decay":False,"leverage":False,
    }
    method_path=output/"method.json"
    if method_path.exists():
        if json.loads(method_path.read_text())!=manifest:
            raise ValueError("Existing holdout results use a different input or method. Preserve them.")
    else:
        if any(output.iterdir()):
            raise ValueError("Existing nonempty holdout folder has no method manifest.")
        method_path.write_text(json.dumps(manifest,indent=2)+"\n")

    print(f"{len(folds)} evaluation periods on the original test partition.",flush=True)
    print("Original test history was previously examined; this is a frozen-method historical diagnostic.",
          flush=True)
    targets=[]
    forced=[]
    reports=[]
    for i,(left,right) in enumerate(folds,1):
        a,b=t.searchsorted([left,right],side="right")
        fit_end=n_train if i==1 else a
        if a<n_train or fit_end>a or fit_end<1 or b-a<2:
            raise ValueError("Invalid training/evaluation boundaries.")
        eval_times=t[a:b]
        fold_dir=output/f"fold_{i:02d}"
        fold_dir.mkdir(exist_ok=True)
        record=fold_dir/"fold_summary.json"
        cache=fold_dir/"evaluation_targets.npy"
        print(f"\nPeriod {i}/{len(folds)}: fit through {t[fit_end-1]}, "
              f"evaluate {left.date()} to {right.date()}",flush=True)
        if record.exists():
            report=json.loads(record.read_text())
            target=np.load(cache,allow_pickle=False)
            if (report["evaluation_start"]!=left.isoformat()
                or report["evaluation_end"]!=right.isoformat()
                or report["last_training_close"]!=t[fit_end-1].isoformat()):
                raise ValueError("Cached fold boundaries differ from the frozen schedule.")
            print("  Reusing completed period.",flush=True)
        else:
            report,reps,prior=fw._screen(data.iloc[:fit_end],parameters,fold_dir)
            # No evaluation data reaches selection. Only after the model is
            # fixed do we extend the bar series and execute that model.
            target=fw._targets(data.iloc[:b],eval_times,reps,report,prior)
            report.update(fold=i,last_training_close=t[fit_end-1].isoformat(),
                          evaluation_start=left.isoformat(),evaluation_end=right.isoformat(),
                          training_rows=int(fit_end))
            np.save(cache,target,allow_pickle=False)
            temp=record.with_suffix(".tmp")
            temp.write_text(json.dumps(report,indent=2)+"\n")
            temp.replace(record)
        if (target.shape!=(len(eval_times),) or not np.isfinite(target).all()
            or (target<0).any() or (target>1).any()):
            raise RuntimeError("Invalid cached or computed targets.")
        f=np.zeros(len(target),dtype=bool)
        f[0]=report["status"]!="SIGNALS_SELECTED"
        forced.append(f)
        targets.append(target)
        reports.append(report)
        print(f"  {report['status']}: {len(report['selected_signals'])} signals.",flush=True)
        if report["reason"]:
            print("  "+report["reason"],flush=True)
        for signal in report["selected_signals"]:
            print(f"  {signal['representation']} / {signal['lookback']} / {signal['weight']:.2%}",
                  flush=True)

    a,b=t.searchsorted([first,end],side="right")
    target=np.concatenate(targets)
    if len(target)!=b-a or a<n_train:
        raise RuntimeError("Evaluation intervals do not match test observations.")
    equity,benchmark=fw._simulate_pipeline(data.close.iloc[a:b].to_numpy(dtype=float),
                                         target,np.concatenate(forced))
    if (not np.isfinite(equity).all() or not np.isfinite(benchmark).all()
        or (equity<=0).any() or (benchmark<=0).any()):
        raise RuntimeError("Invalid portfolio equity.")
    expected = pd.date_range(
        first + pd.Timedelta(days=1), end, freq="D"
    ).as_unit("ns")

    day_ns = pd.Timedelta(days=1).value
    day_ids = (
        (t[a:b].as_unit("ns").asi8
         - first.as_unit("ns").value - 1) // day_ns
    )

    if (day_ids < 0).any() or (day_ids >= len(expected)).any():
        raise RuntimeError("Observations outside evaluation period.")

    daily = pd.DataFrame({
        "strategy": equity,
        "buy_and_hold": benchmark
    }, index=day_ids).groupby(level=0).last()

    daily = daily.reindex(range(len(expected)))
    daily.index = expected
    missing=daily.isna().all(axis=1)
    if (daily.isna().any(axis=1)&~missing).any():
        raise RuntimeError("Inconsistent daily portfolio values.")
    # Same fix as the prior full walk-forward evaluation: carry only known
    # equity, not prices or artificial trades, through days without data.
    daily=daily.ffill().fillna(1.0)
    daily.index.name="day_end_utc"
    sr,sb=fw._sharpe(daily.strategy),fw._sharpe(daily.buy_and_hold)
    result={
        "method":"Frozen non-decaying research pipeline; chronological six-month holdout updates",
        "training_run":folder.name,
        "original_cutoff":cutoff.isoformat(),
        "first_fit_uses_only_original_train":True,
        "evaluation_start":first.isoformat(),"evaluation_end":end.isoformat(),
        "evaluation_days":len(daily),"number_of_periods":len(folds),
        "final_partial_period_included":True,"days_without_observed_prices":int(missing.sum()),
        "strategy_net_sharpe":sr,"buy_and_hold_net_sharpe":sb,
        "sharpe_difference":sr-sb,
        "strategy_cumulative_return_pct":float(100*(daily.strategy.iloc[-1]-1)),
        "buy_and_hold_cumulative_return_pct":float(100*(daily.buy_and_hold.iloc[-1]-1)),
        "test_partition_used":True,"holdout_previously_examined":True,
        "signal_decay":False,"leverage":False,
        "note":"Earlier research examined this holdout; this is not independent confirmation. Later fits use earlier holdout observations only. Complete UTC days are scored; the final shortened six-month period is retained. No fees, weights or parameters selected based on evaluation performance.",
        "folds":reports,
    }
    daily.to_csv(output/"holdout_daily.csv")
    (output/"holdout_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    plot=pd.concat([pd.DataFrame({"strategy":[1.0],"buy_and_hold":[1.0]},index=[first]),daily])
    fig,ax=plt.subplots(figsize=(12,6))
    ax.plot(plot.index,plot.strategy,label=f"Frozen research engine (Sharpe {sr:.3f})",
            color="#2668b8",linewidth=1.6)
    ax.plot(plot.index,plot.buy_and_hold,label=f"Buy and hold (Sharpe {sb:.3f})",
            color="#ea580c",linewidth=1.6)
    for left,_ in folds[1:]:
        ax.axvline(left,color="grey",linestyle=":",linewidth=.8,alpha=.6)
    ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
    ax.set(title="Original test period — frozen research methodology, net of trading costs",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/"holdout_equity.png",dpi=180)
    plt.close(fig)
    print(f"\nNet annualised Sharpe — strategy: {sr:.4f} | buy and hold: {sb:.4f}",flush=True)
    print(f"Days without observations: {missing.sum()}",flush=True)
    print(f"Results: {output.resolve()}",flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder",nargs="?")
    args=parser.parse_args()
    run_holdout(args.run_folder)
