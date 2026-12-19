"""Research-only volatility-matched comparison using the frozen Donchian model.

Place in research/ and run from project root:
    python -m research.volatility_scaled
    python -m research.volatility_scaled results/<completed-run>

Leverage is determined solely from the original training equity's daily
volatility ratio. No return maximisation or test-period leverage fitting.
The constant financing and maintenance margin assumptions are illustrative,
not historical exchange quotes or an actual broker's liquidation rules.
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
from research.backtest import _partition, _targets, _metrics
from research.correlation import latest_run

BORROW_APR = 0.06          # nominal annual interest on borrowed cash only
MAINTENANCE_MARGIN = 0.10  # illustrative equity / BTC notional threshold
YEAR_NS = 365 * 24 * 60 * 60 * 1_000_000_000


def _daily_returns(values):
    equity = np.asarray(values, dtype=float)
    if len(equity) < 2:
        raise ValueError("Too few daily observations for volatility.")
    if not np.isfinite(equity).all() or (equity <= 0).any():
        return None  # volatility after an insolvent account is not meaningful
    return equity / np.r_[1.0, equity[:-1]] - 1.0


def _annual_vol(values):
    returns = _daily_returns(values)
    return None if returns is None else float(returns.std(ddof=1)*np.sqrt(365))


def _training_scale(folder, baseline):
    # This file contains already-completed diagnostics. Select TRAINING
    # rows only; do not use test returns in any scaling decision.
    daily = pd.read_csv(folder/"backtest"/"equity_daily.csv")
    train = daily.loc[daily["period"] == "training",
                      ["timestamp","strategy","buy_and_hold"]].copy()
    train["timestamp"] = pd.to_datetime(train["timestamp"], utc=True)
    train = train.set_index("timestamp").sort_index()
    if train.empty or not train.index.is_unique:
        raise ValueError("Invalid training equity history.")
    if not np.allclose(
        train.iloc[-1].to_numpy(dtype=float),
        [1+baseline["training"][k]["cumulative_return_pct"]/100
         for k in ("strategy","buy_and_hold")],
        atol=1e-10
    ):
        raise ValueError("Training daily equity differs from original report.")
    # Include missing whole calendar days as unchanged equity, if any.
    # Training period ends at midnight and includes complete UTC days.
    train = train.reindex(pd.date_range(train.index[0],train.index[-1],freq="D")).ffill()
    strategy_vol = _annual_vol(train.strategy)
    benchmark_vol = _annual_vol(train.buy_and_hold)
    if strategy_vol is None or benchmark_vol is None or min(strategy_vol,benchmark_vol)<=0:
        raise ValueError("No nonzero training volatility.")
    scale = benchmark_vol/strategy_vol
    return scale, strategy_vol, benchmark_vol


def _equity(prices, times, targets, fee, threshold, scale):
    """Self-financing spot BTC/cash account with borrowing when target > 1.

    Uses the original lagged target, drift-aware threshold, and fee rule.
    Cash below zero represents a loan; interest accrues pro rata with time.
    At the illustrative maintenance threshold, close the whole position and
    stop the simulation. Only minute CLOSE prices are observed here.
    """
    prices = np.asarray(prices, dtype=float)
    targets = np.asarray(targets, dtype=float)*scale
    if (len(prices) < 2 or not np.isfinite(prices).all() or (prices<=0).any()
            or not np.isfinite(targets).all() or (targets<0).any()):
        raise ValueError("Incomplete price or signal history.")
    gross = np.ones(len(prices))
    gross[1:] = prices[1:]/prices[:-1]
    elapsed = np.zeros(len(prices))
    elapsed[1:] = np.diff(times.as_unit("ns").asi8)/YEAR_NS
    interest_factor = np.exp(BORROW_APR*elapsed)

    cash, asset = 1.0,0.0
    equity = np.empty(len(prices))
    liquidated = False
    liquidation_time = None
    uncovered_loss = 0.0
    interest_paid = 0.0
    for i,(factor,target,borrow_factor) in enumerate(zip(gross,targets,interest_factor)):
        if cash < 0:
            interest = -cash*(borrow_factor-1)
            cash -= interest
            interest_paid += interest
        asset *= factor
        wealth = cash+asset
        # A hypothetical account-level maintenance floor, not actual
        # exchange liquidation rules. Check before any voluntary trade.
        if wealth<=0 or (cash<0 and asset>0 and wealth/asset<=MAINTENANCE_MARGIN):
            available = wealth-fee*asset
            uncovered_loss = float(max(0.0,-available))
            equity[i:] = max(0.0,available)
            liquidated = True
            liquidation_time = times[i].isoformat()
            break
        if i==len(prices)-1:
            target=0.0
        difference=target*wealth-asset
        if abs(difference)>=threshold*wealth or i==len(prices)-1:
            delta=difference/(1+fee*target if difference>=0 else 1-fee*target)
            wealth-=fee*abs(delta)
            asset=target*wealth
            cash=wealth-asset
        equity[i]=wealth

    # Buy-and-hold is unchanged and unlevered, with the original entry and exit costs.
    benchmark=prices/prices[0]/(1+fee)
    benchmark[-1]*=1-fee
    return equity,benchmark,{
        "maintenance_liquidation":liquidated,
        "liquidation_time":liquidation_time,
        "uncovered_loss_per_unit_initial_capital":uncovered_loss,
        "borrowing_interest_paid_per_unit_initial_capital":float(interest_paid),
    }


def _daily_frame(times, strategy, benchmark, period):
    # A midnight close belongs to the day just ended, consistent with the backtest.
    days=(times-pd.Timedelta(nanoseconds=1)).normalize()
    frame=pd.DataFrame({"strategy":strategy,"buy_and_hold":benchmark},index=days)
    daily=frame.groupby(level=0).last()
    daily=daily.reindex(pd.date_range(daily.index[0],daily.index[-1],freq="D")).ffill()
    daily.index.name="date"
    daily.insert(0,"period",period)
    return daily


def _period(period,times,prices,targets,mask,fee,threshold,scale,baseline):
    t=times[mask]
    s,b,financing=_equity(prices[mask],t,targets[mask],fee,threshold,scale)
    daily=_daily_frame(t,s,b,period)
    stats={
        "start":t[0].isoformat(),"end":t[-1].isoformat(),
        "strategy":_metrics(s),"buy_and_hold":_metrics(b),
        **financing,
    }
    for key in ("strategy","buy_and_hold"):
        vol=_annual_vol(daily[key])
        stats[key]["annualized_volatility_pct"]=None if vol is None else vol*100
    # The unlevered comparison must reproduce the existing economic test.
    if not np.isclose(stats["buy_and_hold"]["cumulative_return_pct"],
                      baseline[period]["buy_and_hold"]["cumulative_return_pct"],
                      atol=1e-8,rtol=0):
        raise ValueError(f"{period}: benchmark differs from original backtest.")
    return daily,stats


def run_volatility_scaled(run_folder=None):
    folder=latest_run() if run_folder is None else Path(run_folder)
    summary=json.loads((folder/"summary.json").read_text())
    model=json.loads((folder/"weight_training"/"final_weights.json").read_text())
    baseline=json.loads((folder/"backtest"/"backtest_summary.json").read_text())
    if model["training_run"]!=folder.name or model["training_cutoff"]!=summary["training"]["exclusive_cutoff"]:
        raise ValueError("Frozen weights belong to a different run.")
    if model["strategy"]!=summary["strategy"] or model["strategy"]!=getattr(STRATEGY,"__name__",type(STRATEGY).__name__):
        raise ValueError("Strategy does not match frozen weights.")
    if baseline.get("weights")!=model["weights"]:
        raise ValueError("Weights differ from the original backtest.")
    fee=float(model["cost_per_side"])
    threshold=float(model["position_change_threshold"])
    if fee!=baseline["cost_per_side"] or threshold!=baseline["position_change_threshold"]:
        raise ValueError("Execution settings changed since the original backtest.")
    if not 0<=fee<1 or not 0<threshold<=1:
        raise ValueError("Invalid execution settings.")
    if not 0<=BORROW_APR or not 0<MAINTENANCE_MARGIN<1:
        raise ValueError("Invalid hypothetical borrowing or maintenance rate.")

    out=folder/"volatility_scaled"
    if (out/"volatility_scaled_summary.json").is_file():
        raise FileExistsError(f"Scaled test already exists: {out}")
    # FIX THE SCALING BEFORE OPENING THE RAW TEST DATA.
    scale,original_vol,benchmark_vol=_training_scale(folder,baseline)
    if scale*MAINTENANCE_MARGIN>=1 or scale*fee>=1:
        raise ValueError("The estimated target exposure violates the hypothetical margin model.")
    calibration={
        "training_strategy_annualized_volatility_pct":100*original_vol,
        "training_buy_and_hold_annualized_volatility_pct":100*benchmark_vol,
        "fixed_exposure_multiplier":scale,
        "target_annualized_volatility_pct":100*benchmark_vol,
        "borrow_apr":BORROW_APR,
        "hypothetical_maintenance_margin":MAINTENANCE_MARGIN,
        "transaction_cost_per_side":fee,
        "position_change_threshold":threshold,
        "method":"training daily volatility ratio; fixed target-exposure multiplier",
    }
    out.mkdir(exist_ok=True)
    frozen_path=out/"scaling.json"
    if frozen_path.exists():
        if json.loads(frozen_path.read_text())!=calibration:
            raise ValueError("A different calibration is already recorded; do not retune on test results.")
    else:
        frozen_path.write_text(json.dumps(calibration,indent=2)+"\n")
    print(f"Training annual volatility: strategy {100*original_vol:.2f}%, "
          f"BTC {100*benchmark_vol:.2f}%",flush=True)
    print(f"Frozen target multiplier: {scale:.6f}x",flush=True)
    print(f"Borrowing APR: {BORROW_APR:.2%} (assumed); "
          f"maintenance floor: {MAINTENANCE_MARGIN:.2%} (assumed)",flush=True)

    cutoff=pd.Timestamp(model["training_cutoff"])
    start=pd.Timestamp(model["simulation_start"])
    end=pd.Timestamp(model["simulation_end"])
    if not start<end<cutoff:
        raise ValueError("Recorded trading period crosses holdout cutoff.")
    train=_partition(folder/"train.csv",summary["training"])
    test=_partition(folder/"test.csv",summary["holdout"])
    if train.timestamp.iloc[-1]>=cutoff or test.timestamp.iloc[0]<cutoff:
        raise ValueError("Split differs from recorded cutoff.")
    data=pd.concat([train,test],ignore_index=True)
    del train,test
    print("Reconstructing unchanged causal signals; no optimization...",flush=True)
    times,targets=_targets(data,folder,summary,model)
    prices=data["close"].to_numpy(dtype=float)
    training_mask=(times>start)&(times<=end)
    test_mask=times>=cutoff
    td,tm=_period("training",times,prices,targets,training_mask,fee,threshold,scale,baseline)
    vd,vm=_period("test",times,prices,targets,test_mask,fee,threshold,scale,baseline)

    report={
        "scaling":calibration,"training":tm,"test":vm,
        "holdout_previously_examined":True,
        "note":("Fixed multiplier calculated from original training daily volatility, "
                "not optimised for performance. Realized volatility can differ due to "
                "rebalancing, borrowing and compounding. The 6% nominal APR and 10% "
                "maintenance threshold are constant hypothetical assumptions, not "
                "historical exchange rates. No intra-minute liquidation, additional "
                "liquidation penalties, or capacity constraints are modelled. "
                "Each partition starts from cash with continuous signal history.")
    }
    pd.concat([td,vd]).to_csv(out/"equity_daily.csv")
    fig,axes=plt.subplots(2,1,figsize=(12,9))
    for ax,daily,title in zip(axes,(td,vd),("Training — volatility calibration","Test — fixed multiplier")):
        ax.plot(daily.index,daily.strategy,label=f"Volatility-scaled strategy ({scale:.2f}× targets)",color="#2563eb")
        ax.plot(daily.index,daily.buy_and_hold,label="Buy and hold (unlevered)",color="#ea580c")
        ax.axhline(1,color="grey",linestyle="--",linewidth=0.8)
        ax.set_title(title); ax.set_ylabel("Equity (initial capital = 1)")
        ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    fig.savefig(out/"equity_comparison.png",dpi=160)
    plt.close(fig)
    (out/"volatility_scaled_summary.json").write_text(json.dumps(report,indent=2)+"\n")

    print("\nNet performance:")
    print(f"{'Period':<10} {'Portfolio':<20} {'Return':>12} {'Max drawdown':>15} {'Ann. vol':>12}")
    for label,metric in (("Training",tm),("Test",vm)):
        for name,key in (("Scaled strategy","strategy"),("Buy and hold","buy_and_hold")):
            item=metric[key]
            vol=item["annualized_volatility_pct"]
            vol_str="N/A" if vol is None else f"{vol:.2f}%"
            print(f"{label:<10} {name:<20} {item['cumulative_return_pct']:>11.2f}% "
                  f"{item['maximum_drawdown_pct']:>14.2f}% {vol_str:>12}")
        if metric["maintenance_liquidation"]:
            print("  Scaled strategy hit the hypothetical liquidation threshold:",
                  metric["liquidation_time"])
    print("Results:",out.resolve())
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder",nargs="?",help="Completed research run folder (default: latest)")
    args=parser.parse_args()
    run_volatility_scaled(args.run_folder)
