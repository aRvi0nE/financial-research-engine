"""Frozen-weight train/test backtest for the financial research engine.

Place this file in research/. Run from the project root:
    python -m research.backtest
or:
    python -m research.backtest results/<completed-run>

Applies recorded sampling methods, lookbacks, weights and execution settings.
No parameter optimisation or significance tests are performed.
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
from research import sampling
from research.correlation import latest_run
from research.data import load_data
from research.prices import validate_prices


def _partition(path, meta):
    cols = {"timestamp", "close", "volume", "quote_volume", "trade_count"}
    data = load_data(pd.read_csv(path, usecols=lambda c: c in cols))
    if (len(data) != meta["rows"]
            or data.timestamp.iloc[0] != pd.Timestamp(meta["start"])
            or data.timestamp.iloc[-1] != pd.Timestamp(meta["end"])):
        raise ValueError(f"{path.name} does not match the recorded split.")
    return data


def _fixed_representations(data, recorded, configurations):
    """Continue the selected bar constructions through the test period.

    Keep the original evaluation origin. Activity thresholds use only the
    preceding completed UTC days, and bars may cross the split boundary.
    No sampling-method ranking is done on any test price or activity.
    """
    x, absent = sampling._prepare(
        data, "bars", "timestamp", None, None, "close", "volume",
        "quote_volume", "trade_count"
    )
    history_start = pd.Timestamp(recorded["calibration_start"])
    eval_start = pd.Timestamp(recorded["calibration_end"])
    end = x.index[-1]
    a = x.index.searchsorted(history_start, side="right")
    b = x.index.searchsorted(eval_start, side="right")
    history = x.iloc[a:]
    evaluation = x.iloc[b:]
    if history.empty or evaluation.empty:
        raise ValueError("Insufficient sampling history.")
    day_ids = sampling._daily_ids(history.index, history_start)
    days = int(day_ids[-1])+1  # includes the possibly unfinished last day
    eval_ids = day_ids[b-a:]
    trailing_days = int(recorded["adaptive_days"])
    selected = {}
    for representation in dict.fromkeys(r for r, _ in configurations):
        method = recorded["selected_methods"][representation]
        if method is None:
            raise ValueError(f"No original sampling method for {representation}.")
        if method == "time":
            bars = sampling._time_bars(evaluation, representation)
        else:
            if method in absent or method not in history:
                raise ValueError(f"Original sampling activity is unavailable: {method}")
            step = sampling._frequency_step(representation)
            count = sampling._daily_reference_counts(
                history.index, day_ids, days, step
            )
            daily_activity = np.bincount(
                day_ids, weights=history[method].to_numpy(dtype=float),
                minlength=days
            )
            prior_count = sampling._rolling_previous_sum(count, trailing_days)
            prior_activity = sampling._rolling_previous_sum(daily_activity, trailing_days)
            thresholds = sampling._adaptive_thresholds(
                prior_activity, prior_count, method
            )
            bars, _ = sampling.adaptive_activity_bars(
                evaluation, method, eval_ids, thresholds
            )
        # Never publish a reference time bar before its scheduled close.
        selected[representation] = bars.loc[bars.index <= end]
    return selected


def _targets(data, folder, summary, model):
    configs = [(row["representation"], row["parameter"]) for row in model["weights"]]
    weights = np.asarray([row["weight"] for row in model["weights"]], dtype=float)
    if (len(weights) != 3 or len(set(configs)) != 3 or
            not np.isfinite(weights).all() or (weights < 0).any() or
            not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0)):
        raise ValueError("Expected three nonnegative frozen weights summing to one.")
    for row in model["weights"]:
        if row["sampling_method"] != summary["sampling"]["selected_methods"][row["representation"]]:
            raise ValueError("Frozen weights reference a different sampling method.")

    bars = _fixed_representations(data, summary["sampling"], configs)
    prior = pd.read_csv(folder / "features.csv", header=[0, 1], index_col=0)
    prior_times = pd.DatetimeIndex(pd.to_datetime(prior.index, utc=True)).as_unit("ns")
    if len(prior) != summary["observations"]:
        raise ValueError("features.csv does not match recorded training observations.")
    times = pd.DatetimeIndex(data.timestamp).as_unit("ns")
    available = np.ones(len(times), dtype=bool)
    target = np.zeros(len(times), dtype=float)

    for (r, p), weight in zip(configs, weights):
        close = validate_prices(bars[r])
        state = STRATEGY(close, p)
        if not isinstance(state, pd.Series) or not state.index.equals(close.index):
            raise ValueError("Invalid strategy output index.")
        values = state.to_numpy(dtype=float)
        if not (np.isnan(values) | np.isin(values, [-1, 1])).all():
            raise ValueError("Expected +1/-1 directional forecasts.")
        index = state.index.as_unit("ns")

        # Confirm exact historical signals remain unchanged despite extending
        # the bar construction into the holdout. This is a parity check,
        # not selection based on test performance.
        loc = index.searchsorted(prior_times, side="right")-1
        if (loc < 0).any() or not np.array_equal(
            values[loc], prior[(r,p)].to_numpy(dtype=float)
        ):
            raise ValueError(f"Signal reconstruction mismatch: {r}/{p}")

        # Execute at the next observed raw minute close after signal completion.
        pos = index.searchsorted(times, side="left")-1
        aligned = np.full(len(times), np.nan)
        known = pos >= 0
        aligned[known] = values[pos[known]]
        target += weight*(aligned == 1)
        available &= np.isfinite(aligned)

    # Floating-point roundoff can produce a sum infinitesimally above 1.
    target = np.clip(target, 0.0, 1.0)
    target[~available] = np.nan
    return times, target


def _simulate(price, targets, fee, threshold):
    """Same self-financing, fee-adjusted rebalancing as _weight_search.cpp."""
    price = np.asarray(price, dtype=float)
    targets = np.asarray(targets, dtype=float)
    n = len(price)
    if (n < 2 or not np.isfinite(price).all() or (price <= 0).any()
            or not np.isfinite(targets).all() or (targets < 0).any()
            or (targets > 1).any()):
        raise ValueError("Invalid price history or incomplete strategy warm-up.")
    gross = np.ones(n)
    gross[1:] = price[1:]/price[:-1]
    equity = np.empty(n)
    cash, asset = 1.0, 0.0
    for i, (factor, target) in enumerate(zip(gross, targets)):
        asset *= factor
        wealth = cash+asset
        if i == n-1:
            target = 0.0  # terminal liquidation, same as weight training
        difference = target*wealth-asset
        if abs(difference) >= threshold*wealth or i == n-1:
            delta = difference/(1+fee*target if difference >= 0 else 1-fee*target)
            wealth -= fee*abs(delta)
            asset = target*wealth
            cash = wealth-asset
        equity[i] = wealth

    # Start from identical cash at the same first tradable close; charge
    # buy-and-hold an entry fee and an exit fee as well.
    benchmark = price/price[0]/(1+fee)
    benchmark[-1] *= 1-fee
    return equity, benchmark


def _metrics(equity):
    peaks = np.maximum.accumulate(np.r_[1.0,equity])[1:]
    return {
        "cumulative_return_pct": float(100*(equity[-1]-1)),
        "maximum_drawdown_pct": float(100*np.max(1-equity/peaks)),
    }


def _period(name, times, prices, targets, mask, fee, threshold):
    t = times[mask]
    s, b = _simulate(prices[mask], targets[mask], fee, threshold)
    metrics = {
        "start": t[0].isoformat(), "end": t[-1].isoformat(),
        "strategy": _metrics(s), "buy_and_hold": _metrics(b),
    }
    # Compute drawdowns on minute equity, but save and plot daily equity.
    frame = pd.DataFrame({"strategy":s,"buy_and_hold":b}, index=t)
    daily = frame.resample("1D", closed="right", label="right").last().dropna()
    # Use the actual final observed close rather than a future calendar edge.
    daily.index = daily.index.where(daily.index <= t[-1],t[-1])
    daily.index.name = "timestamp"
    daily.insert(0,"period",name)
    return daily, metrics


def run_backtest(run_folder=None):
    folder = latest_run() if run_folder is None else Path(run_folder)
    summary = json.loads((folder/"summary.json").read_text())
    model = json.loads((folder/"weight_training"/"final_weights.json").read_text())
    out = folder/"backtest"
    if (out/"backtest_summary.json").exists():
        raise FileExistsError(f"Backtest already completed in {out}. Keep the frozen result.")
    if model["holdout_analysed"] is not False or summary["holdout"]["analysed"] is not False:
        raise ValueError("Expected a previously frozen training-only model.")
    if model["training_run"] != folder.name or model["training_cutoff"] != summary["training"]["exclusive_cutoff"]:
        raise ValueError("Frozen model belongs to another run or split.")
    if model["strategy"] != summary["strategy"] or model["strategy"] != getattr(STRATEGY,"__name__",type(STRATEGY).__name__):
        raise ValueError("STRATEGY or run does not match the frozen model.")
    fee = float(model["cost_per_side"])
    threshold = float(model["position_change_threshold"])
    if not 0 <= fee < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid frozen execution settings.")
    cutoff = pd.Timestamp(model["training_cutoff"])
    start = pd.Timestamp(model["simulation_start"])
    end = pd.Timestamp(model["simulation_end"])
    if not start < end < cutoff:
        raise ValueError("Recorded trading period crosses the holdout cutoff.")

    print("Loading recorded training and test partitions...",flush=True)
    train = _partition(folder/"train.csv", summary["training"])
    test = _partition(folder/"test.csv", summary["holdout"])
    if train.timestamp.iloc[-1] >= cutoff or test.timestamp.iloc[0] < cutoff:
        raise ValueError("Training/test split does not match cutoff.")
    data = pd.concat([train,test],ignore_index=True)
    del train,test

    print("Continuing the original sampling bars and fixed strategy signals...",flush=True)
    times, targets = _targets(data,folder,summary,model)
    prices = data["close"].to_numpy(dtype=float)

    print("Backtesting fixed weights; no optimization...",flush=True)
    training_mask = (times > start) & (times <= end)
    test_mask = times >= cutoff
    td, tm = _period("training",times,prices,targets,training_mask,fee,threshold)
    vd, vm = _period("test",times,prices,targets,test_mask,fee,threshold)

    # Frozen economic acceptance criterion discussed before examining test equity.
    higher_return = vm["strategy"]["cumulative_return_pct"] > vm["buy_and_hold"]["cumulative_return_pct"]
    lower_drawdown = vm["strategy"]["maximum_drawdown_pct"] < vm["buy_and_hold"]["maximum_drawdown_pct"]
    report = {
        "training":tm, "test":vm,
        "test_higher_cumulative_return":higher_return,
        "test_lower_maximum_drawdown":lower_drawdown,
        "economic_test_verdict":"PASS" if higher_return and lower_drawdown else "FAIL",
        "holdout_analysed":True,
        "cost_per_side":fee, "position_change_threshold":threshold,
        "weights":model["weights"],
        "note":"Training and test both start from cash with equity 1; signal history is carried across the split. Earlier BTC research examined this holdout period. This is an economic performance comparison, not a new significance test."
    }
    out.mkdir(exist_ok=True)
    pd.concat([td,vd]).to_csv(out/"equity_daily.csv")
    fig,axes = plt.subplots(2,1,figsize=(12,9))
    for ax,daily,title in zip(axes,(td,vd),("Training — weights fitted here","Test — fixed weights")):
        ax.plot(daily.index,daily.strategy,label="Combined strategy",color="#2563eb")
        ax.plot(daily.index,daily.buy_and_hold,label="Buy and hold",color="#ea580c")
        ax.axhline(1,color="grey",linestyle="--",linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Equity (initial capital = 1)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"equity_comparison.png",dpi=160)
    plt.close(fig)
    (out/"backtest_summary.json").write_text(json.dumps(report,indent=2)+"\n")

    print("\nNet performance (both start at 1):")
    print(f"{'Period':<10} {'Portfolio':<16} {'Return':>12} {'Max drawdown':>15}")
    for label,metric in (("Training",tm),("Test",vm)):
        for p,key in (("Combined","strategy"),("Buy and hold","buy_and_hold")):
            item=metric[key]
            print(f"{label:<10} {p:<16} {item['cumulative_return_pct']:>11.2f}% {item['maximum_drawdown_pct']:>14.2f}%")
    print("Test economic verdict:",report["economic_test_verdict"])
    print("Results:",out.resolve())
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder",nargs="?",help="Completed research run folder (default: latest)")
    args=parser.parse_args()
    run_backtest(args.run_folder)
