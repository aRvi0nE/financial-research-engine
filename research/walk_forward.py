"""Walk-forward test: original averaged weights versus equal weights.

Run from the existing project root:
    python -m research.walk_forward [results/run-folder]

Only train.csv is used. Signal identities and sampling methods are fixed from
the previous research; no new model, threshold, or signal selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.correlation import latest_run
from research.weight_training import (
    _check_inputs, _prepare, WINDOW_DAYS, FEE_PER_SIDE, POSITION_THRESHOLD,
)

INITIAL_YEARS = 2
EVALUATION_MONTHS = 6


def _schedule(start, end):
    """Use complete six-calendar-month periods, starting after two years."""
    first = start + pd.DateOffset(years=INITIAL_YEARS)
    folds = []
    left = first
    while True:
        right = first + pd.DateOffset(months=EVALUATION_MONTHS * (len(folds)+1))
        if right > end:
            break
        folds.append((left, right))
        left = right
    if not folds:
        raise ValueError("Insufficient history for a complete walk-forward period.")
    return folds


def _daily_equity(gross, day, code, day_weights, fee, threshold):
    """One continuous evaluation portfolio; do not reset at weight updates."""
    n = len(gross)
    nd = len(day_weights)
    if n < 2 or day[0] != 0 or day[-1] != nd-1:
        raise ValueError("Invalid evaluation interval.")
    # Exact same self-financing rebalance as the original trainer.
    patterns = ((np.arange(8)[:, None] >> np.arange(3)[None, :]) & 1)
    target_table = np.clip(day_weights @ patterns.T, 0, 1)
    equity = np.full(nd, np.nan)
    cash, asset = 1.0, 0.0
    for i in range(n):
        d = day[i]
        asset *= gross[i]
        wealth = cash + asset
        target = 0.0 if i == n-1 else target_table[d, code[i]]
        difference = target*wealth-asset
        if abs(difference) >= threshold*wealth or i == n-1:
            delta = difference/(1+fee*target if difference >= 0 else 1-fee*target)
            wealth -= fee*abs(delta)
            asset = target*wealth
            cash = wealth-asset
        if i == n-1 or day[i+1] != d:
            equity[d] = cash+asset
    if not np.isfinite(equity).all() or (equity <= 0).any():
        raise RuntimeError("Missing daily equity or invalid portfolio value.")
    return equity


def _sharpe(equity):
    returns = np.diff(np.r_[1.0, equity])/np.r_[1.0, equity[:-1]]
    sd = returns.std(ddof=1)
    return float(np.sqrt(365)*returns.mean()/sd) if sd > 1e-12 else 0.0


def run_walk_forward(run_folder=None):
    folder = latest_run() if run_folder is None else Path(run_folder)
    summary = json.loads((folder / "summary.json").read_text())
    model = json.loads((folder / "weight_training" / "final_weights.json").read_text())
    if (model["strategy"] != summary["strategy"]
        or model["training_run"] != folder.name
        or model["training_cutoff"] != summary["training"]["exclusive_cutoff"]
        or model["holdout_analysed"] is not False
        or model["window_days"] != WINDOW_DAYS or WINDOW_DAYS != 234
        or model["window_step_days"] != 1
        or model["weight_grid_step"] != 0.01
        or model["weight_grid_combinations"] != 5151
        or model["cost_per_side"] != FEE_PER_SIDE
        or model["position_change_threshold"] != POSITION_THRESHOLD):
        raise ValueError("Original weight-training settings do not match.")
    configs = tuple((w["representation"], w["parameter"]) for w in model["weights"])
    _check_inputs(folder, summary, configs)
    output = folder / "walk_forward"
    if output.exists():
        raise FileExistsError(f"Preserve or rename the existing {output} before rerunning.")

    print(f"Training-only historical walk-forward: {folder.resolve()}", flush=True)
    print("Reconstructing original signals and execution data...", flush=True)
    start, end, nd, gross, day, code, methods = _prepare(folder, summary, configs)
    if (start != pd.Timestamp(model["simulation_start"])
        or end != pd.Timestamp(model["simulation_end"])
        or nd != model["days"]
        or any(methods[w["representation"]] != w["sampling_method"] for w in model["weights"])):
        raise ValueError("Simulation interval or sampling methods differ from original training.")
    if (len(day) != len(gross) or len(code) != len(day) or day[0] != 0
        or day[-1] != nd-1 or (np.bincount(day, minlength=nd)==0).any()):
        raise ValueError("Incomplete simulation days.")

    folds = _schedule(start, end)
    cuts = [int((left-start)/pd.Timedelta(days=1)) for left, _ in folds]
    stops = [int((right-start)/pd.Timedelta(days=1)) for _, right in folds]
    for i,(left,right) in enumerate(folds,1):
        print(f"Fold {i}: train {start.date()} to {left.date()}; "
              f"evaluate {left.date()} to {right.date()}", flush=True)
    print("Only complete six-month periods are evaluated.", flush=True)

    # Train every prefix in one compiled search. Full-period weights are
    # computed ONLY to verify agreement with the previously saved trainer.
    with tempfile.TemporaryDirectory(prefix="financial_walk_forward_") as tmp:
        tmp = Path(tmp)
        exe, binary, result_file = tmp/"search", tmp/"input.bin", tmp/"weights.csv"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp",
                        str(Path(__file__).with_name("_walk_forward_search.cpp")),
                        "-o", str(exe)], check=True)
        with binary.open("wb") as file:
            np.asarray([len(gross), nd], dtype="<i8").tofile(file)
            np.asarray(gross, dtype="<f8").tofile(file)
            np.asarray(day, dtype="<i4").tofile(file)
            np.asarray(code, dtype="u1").tofile(file)
        subprocess.run([str(exe), str(binary), str(result_file), str(WINDOW_DAYS),
                        str(model["cost_per_side"]), str(model["position_change_threshold"]),
                        *map(str, cuts+[nd])], check=True)
        all_weights = pd.read_csv(result_file)

    weight_cols = ["weight_1", "weight_2", "weight_3"]
    W = all_weights[weight_cols].to_numpy(dtype=float)
    if (all_weights["training_days"].tolist() != cuts+[nd]
        or all_weights["number_of_windows"].tolist() != [c-WINDOW_DAYS+1 for c in cuts+[nd]]
        or not np.isfinite(W).all() or (W < 0).any()
        or not np.allclose(W.sum(axis=1), 1.0, atol=1e-10, rtol=0)):
        raise RuntimeError("Incomplete or invalid expanding-window weights.")
    recorded = np.asarray([w["weight"] for w in model["weights"]])
    if not np.allclose(W[-1], recorded, atol=1e-10, rtol=0):
        raise RuntimeError("Full-history parity check failed: original averaged weights "
                           "were not reproduced. Do not interpret these evaluation results.")
    print("Full-history parity check passed.", flush=True)
    fitted = W[:-1].copy()  # discard parity-only weights

    first, last = cuts[0], stops[-1]
    eval_days = last-first
    day_weights = np.zeros((eval_days,3))
    records = []
    for i,((left,right),cut,stop,w) in enumerate(zip(folds,cuts,stops,fitted),1):
        day_weights[cut-first:stop-first] = w
        records.append({
            "fold":i, "training_start":start.isoformat(),
            "training_end":left.isoformat(),
            "evaluation_start":left.isoformat(), "evaluation_end":right.isoformat(),
            "number_of_training_windows":cut-WINDOW_DAYS+1,
            **{f"weight_{r}_{p}":float(x) for (r,p),x in zip(configs,w)},
        })
        print(f"Fold {i} frozen weights: "+", ".join(f"{x:.4%}" for x in w), flush=True)
    if not np.allclose(day_weights.sum(axis=1),1.0,atol=1e-10,rtol=0):
        raise RuntimeError("Incomplete evaluation weight schedule.")

    # At the first evaluated close both portfolios start in cash. At later
    # fold boundaries, holdings carry forward and new targets use only the
    # preceding training prefix. The usual 5% threshold applies to changes.
    use = (day >= first) & (day < last)
    dg = gross[use].copy()
    dg[0]=1.0
    dd, dc = day[use]-first, code[use]
    fee, threshold = model["cost_per_side"], model["position_change_threshold"]
    print("Evaluating the two portfolios on exactly the same days...", flush=True)
    trained = _daily_equity(dg,dd,dc,day_weights,fee,threshold)
    equal = _daily_equity(dg,dd,dc,np.full_like(day_weights,1/3),fee,threshold)
    sr_trained, sr_equal = _sharpe(trained), _sharpe(equal)
    dates = pd.date_range(folds[0][0]+pd.Timedelta(days=1), periods=eval_days, freq="D")
    equity = pd.DataFrame({"trained_weights":trained,"equal_weights":equal},index=dates)
    equity.index.name = "day_end_utc"
    result = {
        "method":"expanding walk-forward, 2 years initial training, 6 calendar months evaluation",
        "scope":"weight averaging only; three previously selected signals and sampling methods fixed",
        "training_run":folder.name,
        "training_origin":start.isoformat(),
        "evaluation_start":folds[0][0].isoformat(),
        "evaluation_end":folds[-1][1].isoformat(),
        "unused_final_partial_period_days":int((end-folds[-1][1])/pd.Timedelta(days=1)),
        "evaluation_days":eval_days,
        "number_of_folds":len(folds),
        "window_days":WINDOW_DAYS,
        "cost_per_side":fee, "position_change_threshold":threshold,
        "trained_weights_net_sharpe":sr_trained,
        "equal_weights_net_sharpe":sr_equal,
        "sharpe_difference":sr_trained-sr_equal,
        "higher_net_sharpe":("trained_weights" if sr_trained>sr_equal else
                             "equal_weights" if sr_equal>sr_trained else "tie"),
        "full_history_weight_parity_passed":True,
        "test_partition_used":False,
        "note":"Historical diagnostic, not independent confirmation: sampling and signal selection used the full original training partition. Each new set of weights uses only earlier days. No leverage. Positions carry across evaluation boundaries; liquidate only at final evaluation close. Higher Sharpe is a descriptive comparison, not a significance test.",
    }
    output.mkdir()
    pd.DataFrame(records).to_csv(output/"walk_forward_weights.csv",index=False)
    equity.to_csv(output/"walk_forward_daily.csv")
    (output/"walk_forward_summary.json").write_text(json.dumps(result,indent=2)+"\n")

    plot = pd.concat([pd.DataFrame({"trained_weights":[1.0],"equal_weights":[1.0]},
                                   index=[folds[0][0]]),equity])
    fig,ax=plt.subplots(figsize=(12,6))
    ax.plot(plot.index,plot["trained_weights"],label=f"Averaged weights (Sharpe {sr_trained:.3f})",
            color="#2668b8",linewidth=1.6)
    ax.plot(plot.index,plot["equal_weights"],label=f"Equal weights (Sharpe {sr_equal:.3f})",
            color="#ea580c",linewidth=1.6)
    for left,_ in folds[1:]:
        ax.axvline(left,color="grey",linestyle=":",linewidth=0.8,alpha=.6)
    ax.axhline(1,color="grey",linestyle="--",linewidth=.8)
    ax.set(title="Walk-forward: averaged weights vs equal weights (net of trading costs)",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/"walk_forward_equity.png",dpi=180)
    plt.close(fig)
    print(f"\nNet annualised Sharpe — averaged: {sr_trained:.4f} | equal: {sr_equal:.4f}")
    print(f"Difference: {sr_trained-sr_equal:+.4f}")
    print(f"Outputs: {output.resolve()}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder",nargs="?")
    args = parser.parse_args()
    run_walk_forward(args.run_folder)
