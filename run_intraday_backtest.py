"""Development-only, chronological intraday stop backtests."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from research.general.signal_study import load_training
from research.general.signal_walk_forward import parameter_grid, development_folds, select_fold
from research.general.barrier_execution import BarrierSettings, sleeve_returns
from research.general.sleeve_weights import fit_weights, compare_sharpes
from research.general.execution import sharpe
from strategies.intraday_trend import study_spec, ORIGINAL
from strategies.intraday_trend_execution import (stop_distances,session_schedule,
    EXIT_VARIANTS,ORIGINAL_REPRESENTATION,ATR_LENGTH,INITIAL_ATR,TRAIL_ATR)


def days_between(left,right):
    return pd.date_range(left,right-pd.Timedelta("1d"),freq="D",name="day_utc")


def wealth(returns):
    return (1.+returns).cumprod()


def metrics(e):
    sr=sharpe(e)
    dd=e/pd.concat([pd.Series([1.]),e.reset_index(drop=True)],ignore_index=True).cummax().iloc[1:].set_axis(e.index)-1.
    return dict(net_sharpe=sr,return_pct=float(100*(e.iloc[-1]-1)),
                max_drawdown_pct=float(100*dd.min()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="results/20261218T013640_689659Z")
    parser.add_argument("--cutoff")
    parser.add_argument("--timestamp-unit",choices=["s","ms","us","ns"])
    parser.add_argument("--output-dir",default="results")
    parser.add_argument("--long-only",action="store_true")
    args=parser.parse_args()
    minute,cutoff=load_training(args.data,cutoff=args.cutoff,timestamp_unit=args.timestamp_unit,
                                fields=("open","high","low","close"))
    if ((minute.high<minute[["open","close"]].max(axis=1))|
        (minute.low>minute[["open","close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC candles.")
    settings=BarrierSettings(allow_short=not args.long_only)
    spec=study_spec(); configs=parameter_grid(spec)
    folds=development_folds(minute.index)
    first,last=folds[0][0],folds[-1][1]
    days=days_between(first,last)
    out=Path(args.output_dir)/("intraday_backtest_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame.from_dict(configs,orient="index").rename_axis("candidate_id").to_csv(out/"parameters.csv")
    print(f"{len(folds)} chronological folds | development only | cutoff {cutoff}",flush=True)
    panels={}; distances={}
    for r in spec.representations:
        print(f"Building causal {r} signals and ATR distances...",flush=True)
        panels[r]=spec.observe(minute,r,configs)
        distances[r]=stop_distances(minute,r)
    ref=(ORIGINAL_REPRESENTATION,next(c for c,v in configs.items() if v==ORIGINAL))
    # Generate every potentially needed session range once. No test data.
    history_start=minute.index[0].ceil("D")
    all_bounds,excluded=session_schedule(minute,history_start,last)
    pd.DataFrame({"excluded_incomplete_day_utc":[str(d) for d in excluded]}).to_csv(
        out/"incomplete_sessions.csv",index=False)
    bounds_by_day={b[0]:b for b in all_bounds}
    daily_cache={}
    trades=[]

    def ledger(rep,cid,variant):
        key=(rep,cid,variant)
        if key in daily_cache:
            return daily_cache[key]
        s=panels[rep].signals[cid]
        initial,trail=distances[rep]
        # Include the warmup dates as cash but training starts only after
        # all selected sleeves' first available signal observation.
        bounds=[b for day,b in bounds_by_day.items() if day>=s.index[0].normalize()]
        ret,log=sleeve_returns(minute,s,initial,trail if variant=="trailing_stop" else None,
                               bounds,settings)
        daily_cache[key]=ret.reindex(days_between(history_start,last),fill_value=0.)
        if len(log):
            log.insert(0,"variant",variant); log.insert(0,"candidate_id",cid)
            log.insert(0,"representation",rep); trades.append(log)
        return daily_cache[key]

    def matrix(keys,variant,idx):
        if not keys:
            return pd.DataFrame(index=idx)
        return pd.concat([ledger(r,c,variant).reindex(idx).rename(f"{r}|{c}")
                          for r,c in keys],axis=1)

    ret=pd.DataFrame(index=days)
    for variant in EXIT_VARIANTS:
        ret[f"{variant}_original"]=ledger(*ref,variant).loc[days]
        for kind in ("equal","trained","selected"):
            ret[f"{variant}_{kind}"]=0.
    reports=[]; any_fit={v:False for v in EXIT_VARIANTS}
    for i,(left,right) in enumerate(folds,1):
        fdir=out/f"fold_{i:02d}"; fdir.mkdir()
        reps,stats=select_fold(minute,panels,configs,spec,left,fdir)
        di=days_between(left,right)
        report=dict(fold=i,evaluation_start=str(left),evaluation_end=str(right),
                    selected=[dict(representation=r,candidate_id=c,**configs[c]) for r,c in reps],
                    **stats,weighting={})
        print(f"Fold {i}/{len(folds)}: {stats['significant_comparisons']} significant; "
              f"{len(reps)} representatives | family p={stats['family_p']}",flush=True)
        for variant in EXIT_VARIANTS:
            eq=np.full(len(reps),1./len(reps)) if reps else np.empty(0)
            # Prior development folds only determine whether fitted weights
            # have demonstrated a sufficient Sharpe improvement.
            hist=ret.loc[ret.index<left]
            prior=compare_sharpes(wealth(hist[f"{variant}_equal"]),
                                  wealth(hist[f"{variant}_trained"]),any_fit[variant])
            # Training returns end strictly before the evaluation fold.
            if reps:
                fit_start=max(panels[r].signals.index[0].ceil("D") for r,c in reps)
                training_idx=days_between(fit_start,left)
                train=matrix(reps,variant,training_idx)
            else:
                train=pd.DataFrame(index=days_between(history_start,left))
            weights,fit=fit_weights(train,fdir/variant)
            evaluation=matrix(reps,variant,di)
            x=evaluation.to_numpy(dtype=float)
            e=x@eq if reps else np.zeros(len(di))
            t=x@weights if reps else np.zeros(len(di))
            choose=bool(prior["significant_improvement"] and fit["status"]=="TRAINED")
            ret.loc[di,f"{variant}_equal"]=e
            ret.loc[di,f"{variant}_trained"]=t
            ret.loc[di,f"{variant}_selected"]=t if choose else e
            any_fit[variant]|=fit["status"]=="TRAINED"
            report["weighting"][variant]=dict(fit=fit,prior_evidence=prior,
                                               applied="trained" if choose else "equal")
            if reps:
                train.to_csv(fdir/variant/"training_sleeve_returns.csv")
                evaluation.to_csv(fdir/variant/"evaluation_sleeve_returns.csv")
        reports.append(report)
        (fdir/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if ret.isna().any().any():
        raise RuntimeError("Unexpected missing portfolio returns.")
    equity=(1.+ret).cumprod()
    # Benchmark holds continuously over the identical UTC calendar interval.
    # Last observed price on each day, not the next session's opening price.
    px0=minute.close.loc[minute.index<=first].iloc[-1]
    daily_price=minute.close.loc[(minute.index>first)&(minute.index<=last)].groupby(
        (minute.close.loc[(minute.index>first)&(minute.index<=last)].index-
         pd.Timedelta(nanoseconds=1)).normalize()).last().reindex(days).ffill().fillna(px0)
    equity["buy_and_hold"]=daily_price/px0/(1+settings.cost_per_side)
    equity.loc[days[-1],"buy_and_hold"]*=1-settings.cost_per_side
    equity.to_csv(out/"daily_equity.csv")
    ret.to_csv(out/"daily_strategy_returns.csv")
    # Export trades of every simulated sleeve, including fitting history;
    # fold summaries identify which sleeves were actually used in evaluation.
    if trades:
        pd.concat(trades,ignore_index=True).to_csv(out/"sleeve_trades.csv",index=False)
    result=dict(study="intraday_trend_development_backtest",holdout_analysed=False,
                cutoff=str(cutoff),evaluation_start=str(first),evaluation_end=str(last),
                settings=dict(position="long_short" if settings.allow_short else "long_cash",
                              cost_per_side=settings.cost_per_side,
                              short_borrow_apr=settings.short_borrow_apr,maintenance=settings.maintenance,
                              atr_length=ATR_LENGTH,initial_atr=INITIAL_ATR,trail_atr=TRAIL_ATR),
                excluded_incomplete_sessions=len([d for d in excluded if first<=d<last]),
                original_reference=dict(representation=ref[0],candidate_id=ref[1],**ORIGINAL),
                metrics={c:metrics(equity[c]) for c in equity},folds=reports,
                final_weight_comparison={v:compare_sharpes(equity[f"{v}_equal"],equity[f"{v}_trained"],
                                                          any_fit[v]) for v in EXIT_VARIANTS})
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for variant in EXIT_VARIANTS:
        fig,ax=plt.subplots(figsize=(13,6))
        for col in (f"{variant}_original",f"{variant}_selected",f"{variant}_equal",
                    f"{variant}_trained","buy_and_hold"):
            e=equity[col]; sr=result["metrics"][col]["net_sharpe"]
            ax.plot(e.index+pd.Timedelta(days=1),e,label=f"{col} ({sr if sr is None else round(sr,3)})")
        for l,r in folds:
            ax.axvline(l,color="grey",linestyle=":",alpha=.35)
        ax.axhline(1.,color="grey",linestyle="--",alpha=.7)
        ax.set(title=f"Development only — {variant}, net modeled costs",
               ylabel="Equity (initial capital = 1)",xlabel="UTC day end")
        ax.legend(); fig.tight_layout(); fig.savefig(out/f"{variant}_equity.png",dpi=150)
        plt.close(fig)
    print("Results:",out.resolve(),flush=True)
    print(pd.DataFrame(result["metrics"]).T.to_string(),flush=True)


if __name__=="__main__":
    main()
