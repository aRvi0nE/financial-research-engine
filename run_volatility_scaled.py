"""Fixed volatility matching for the configured, already researched strategy.

The exposure multiplier comes from unlevered development volatility only.
Both development and holdout are shown, but the development result is the
calibration period, and the historical holdout has already been inspected.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_engine import DATA, STRATEGY
from research.general import ExecutionSpec, run_engine

def _read_result(folder):
    daily=pd.read_csv(folder/"daily.csv",index_col="day_end_utc",parse_dates=True)
    daily.index=pd.to_datetime(daily.index,utc=True)
    if (daily.empty or daily.index.has_duplicates or
            not daily.index.is_monotonic_increasing or daily.shape[1]!=2):
        raise ValueError("Invalid daily equity file.")
    if not daily.index.equals(pd.date_range(daily.index[0],daily.index[-1],freq="D")):
        raise ValueError("Volatility matching requires the same complete calendar days.")
    summary=json.loads((folder/"summary.json").read_text())
    return daily,summary


def annual_vol(equity):
    a=np.asarray(equity,dtype=float)
    if len(a)<2 or not np.isfinite(a).all() or (a<=0).any():
        return None
    r=a/np.r_[1.,a[:-1]]-1.
    return float(np.std(r,ddof=1)*np.sqrt(365))


def _metrics(equity):
    a=np.asarray(equity,dtype=float)
    peak=np.maximum.accumulate(np.r_[1.,a])[1:]
    return dict(cumulative_return_pct=float(100*(a[-1]-1)),
                maximum_daily_close_drawdown_pct=float(100*np.max(1-a/peak)),
                annualized_volatility_pct=(None if annual_vol(a) is None else 100*annual_vol(a)))


def _compare(unlevered,scaled):
    a,old=_read_result(unlevered)
    b,new=_read_result(scaled)
    if not a.index.equals(b.index) or not np.array_equal(a.buy_and_hold.to_numpy(),b.buy_and_hold.to_numpy()):
        raise RuntimeError("The benchmark or evaluation dates changed between execution modes.")
    combined=pd.DataFrame({"unlevered":a.strategy,"scaled":b.strategy,"buy_and_hold":a.buy_and_hold})
    report={
        "start":old["evaluation_start"],"end":old["evaluation_end"],
        "unlevered":dict(_metrics(combined.unlevered),sharpe=old["strategy_net_sharpe"]),
        "scaled":dict(_metrics(combined.scaled),sharpe=new["strategy_net_sharpe"]),
        "buy_and_hold":dict(_metrics(combined.buy_and_hold),sharpe=old["buy_and_hold_net_sharpe"]),
        "scaled_execution_details":new["execution_details"],
        "unlevered_result":str(unlevered.resolve()),"scaled_result":str(scaled.resolve()),
    }
    return combined,report


def run_scaled(data,strategy,*,reuse_legacy,long_apr,maintenance,output_dir="results"):
    baseline=ExecutionSpec(position="long_cash")
    kwargs=dict(output_dir=output_dir,reuse_legacy=reuse_legacy)
    # No test partition can reach this call or the multiplier calculation.
    dev=run_engine(data,strategy,baseline,stage="development",**kwargs)
    daily,meta=_read_result(dev)
    vs,vb=annual_vol(daily.strategy),annual_vol(daily.buy_and_hold)
    if vs is None or vb is None or min(vs,vb)<=0:
        raise ValueError("Cannot calibrate leverage from zero or invalid development volatility.")
    scale=vb/vs
    policy=replace(baseline,exposure_multiplier=scale,
        long_borrow_apr=long_apr if scale>1 else None,
        maintenance_margin=maintenance if scale>1 else None)
    calibration=dict(method="fixed ratio of unlevered daily development volatilities",
        strategy=strategy.name,evaluation_start=meta["evaluation_start"],
        evaluation_end=meta["evaluation_end"],
        unlevered_strategy_volatility_pct=vs*100,
        unlevered_buy_and_hold_volatility_pct=vb*100,
        exposure_multiplier=scale,borrow_apr=long_apr,maintenance_margin=maintenance,
        cost_per_side=baseline.cost_per_side,position_threshold=baseline.position_threshold,
        development_results=str(dev.resolve()),
        note="The development curve is a calibration-period comparison, not a pre-fixed leverage backtest. The multiplier is never fitted on holdout.")
    key=hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest()[:16]
    out=Path(output_dir)/f"volatility_matched_{key}"
    out.mkdir(parents=True,exist_ok=True)
    # Write the fixed multiplier before opening any test prices.
    (out/"calibration.json").write_text(json.dumps(calibration,indent=2,allow_nan=False)+"\n")
    print(f"\nFrozen exposure multiplier: {scale:.6f}x",flush=True)
    print(f"Development volatility: strategy {vs:.2%}, buy and hold {vb:.2%}",flush=True)
    scaled_dev=run_engine(data,strategy,policy,stage="development",**kwargs)
    # Exact same forecast selection and predefined schedule; no optimization.
    test=run_engine(data,strategy,baseline,stage="holdout",**kwargs)
    scaled_test=run_engine(data,strategy,policy,stage="holdout",**kwargs)
    d,dm=_compare(dev,scaled_dev)
    t,tm=_compare(test,scaled_test)
    d.to_csv(out/"development_daily.csv")
    t.to_csv(out/"holdout_daily.csv")
    result=dict(calibration=calibration,development=dm,holdout=tm,
        note="Previously examined holdout; historical comparison, not fresh independent confirmation. "
             "Long cash borrowing accrues on negative cash, with a hypothetical constant APR "
             "and observed-close maintenance liquidation. No intraminute liquidation or real exchange "
             "margin schedule. Initial equity is reset to 1 in each evaluation period. "
             "Realized volatility need not exactly match because execution, borrowing and compounding are nonlinear.")
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    fmt=lambda v:"undefined" if v is None else f"{v:.3f}"
    for ax,frame,stats,title in zip(axes,(d,t),(dm,tm),
            ("Development — multiplier calibrated here","Holdout — fixed multiplier")):
        first=pd.Timestamp(stats["start"])
        plot=pd.concat([pd.DataFrame({c:[1.] for c in frame},index=[first]),frame])
        for col,label,color in (
            ("scaled",f"Volatility-matched ({scale:.2f}× targets)","#2563eb"),
            ("unlevered","Original unlevered strategy","#16a34a"),
            ("buy_and_hold","Unlevered buy and hold","#ea580c")):
            ax.plot(plot.index,plot[col],label=f"{label} (Sharpe {fmt(stats[col]['sharpe'])})",color=color)
        ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
        ax.set(title=title,ylabel="Equity (initial capital = 1)")
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"equity_comparison.png",dpi=180)
    plt.close(fig)
    print(f"\nVolatility-matched results: {out.resolve()}",flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DATA)
    parser.add_argument("--reuse-legacy",action="store_true",
                        help="Use the already computed original Donchian forecasts.")
    parser.add_argument("--long-borrow-apr",type=float,required=True)
    parser.add_argument("--maintenance-margin",type=float,required=True)
    args=parser.parse_args()
    # Check modeling assumptions before doing any work.
    if not np.isfinite(args.long_borrow_apr) or args.long_borrow_apr<0:
        parser.error("--long-borrow-apr must be a nonnegative finite fraction.")
    if not np.isfinite(args.maintenance_margin) or not 0<args.maintenance_margin<1:
        parser.error("--maintenance-margin must be between zero and one.")
    run_scaled(args.data,STRATEGY,reuse_legacy=args.reuse_legacy,
               long_apr=args.long_borrow_apr,maintenance=args.maintenance_margin)
