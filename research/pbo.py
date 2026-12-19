"""CSCV Probability of Backtest Overfitting for the fixed 3-signal weight grid.

Run from the existing project root:
    python -m research.pbo [results/run-folder]

Uses original training data only, the original 1% weight search and net Sharpe.
Does not test prior signal selection, rolling winner averaging, or leverage.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
import subprocess
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.correlation import latest_run
from research.weight_training import (
    _check_inputs, _prepare, FEE_PER_SIDE, POSITION_THRESHOLD,
)

BLOCKS = 16


def run_pbo(run_folder=None):
    folder = latest_run() if run_folder is None else Path(run_folder)
    summary = json.loads((folder / "summary.json").read_text())
    model = json.loads((folder / "weight_training" / "final_weights.json").read_text())
    if (model["strategy"] != summary["strategy"]
        or model["training_run"] != folder.name
        or model["training_cutoff"] != summary["training"]["exclusive_cutoff"]
        or model["holdout_analysed"] is not False
        or model["weight_grid_step"] != 0.01
        or model["weight_grid_combinations"] != 5151
        or model["cost_per_side"] != FEE_PER_SIDE
        or model["position_change_threshold"] != POSITION_THRESHOLD):
        raise ValueError("Weight training settings do not match the original grid and run.")
    configs = tuple((w["representation"], w["parameter"]) for w in model["weights"])
    _check_inputs(folder, summary, configs)
    print(f"Training-only PBO: {folder.resolve()}", flush=True)
    print("Reconstructing original signals and execution data...", flush=True)
    start, end, nd, gross, day, code, methods = _prepare(folder, summary, configs)
    if (start != pd.Timestamp(model["simulation_start"])
        or end != pd.Timestamp(model["simulation_end"])
        or nd != model["days"]
        or any(methods[w["representation"]] != w["sampling_method"] for w in model["weights"])):
        raise ValueError("Simulation interval or sampling differs from original weight training.")

    length, discarded = divmod(nd, BLOCKS)
    if length < 2:
        raise ValueError("Too few days to construct equal-sized blocks.")
    print(f"{BLOCKS} blocks of {length} days; first {discarded} days excluded from scoring.",
          flush=True)
    output = folder / "pbo"
    if output.exists():
        raise FileExistsError(f"Preserve or rename the existing {output} before rerunning.")
    with tempfile.TemporaryDirectory(prefix="financial_pbo_") as tmp:
        tmp = Path(tmp)
        exe, binary = tmp / "search", tmp / "input.bin"
        splits_file, hist_file = tmp / "splits.csv", tmp / "histogram.csv"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp",
                        str(Path(__file__).with_name("_pbo_search.cpp")),
                        "-o", str(exe)], check=True)
        with binary.open("wb") as file:
            np.asarray([len(gross), nd], dtype="<i8").tofile(file)
            np.asarray(gross, dtype="<f8").tofile(file)
            np.asarray(day, dtype="<i4").tofile(file)
            np.asarray(code, dtype="u1").tofile(file)
        subprocess.run([str(exe), str(binary), str(splits_file), str(hist_file),
                        str(model["cost_per_side"]),
                        str(model["position_change_threshold"])], check=True)
        splits = pd.read_csv(splits_file)
        hist = pd.read_csv(hist_file)

    expected = comb(BLOCKS, BLOCKS // 2)
    if (len(splits) != expected or not np.isfinite(splits.to_numpy()).all()
        or splits["training_block_mask"].nunique() != expected
        or not splits["failure_fraction"].between(0, 1).all()
        or not splits["mean_winner_oos_percentile"].between(0, 1).all()
        or (splits["tied_winners"] < 1).any()
        or not np.isfinite(hist.to_numpy()).all()
        or not np.isclose(hist["probability"].sum(), 1)):
        raise RuntimeError("Invalid or incomplete PBO results.")

    pbo = float(splits["failure_fraction"].mean())
    result = {
        "method": "CSCV Probability of Backtest Overfitting (Bailey et al.)",
        "scope": "conditional on fixed three signals; original unlevered weight grid only",
        "training_run": folder.name,
        "scoring_start": (start + pd.Timedelta(days=discarded)).isoformat(),
        "scoring_end": end.isoformat(),
        "blocks": BLOCKS,
        "days_per_block": length,
        "initial_days_excluded_from_scoring": discarded,
        "number_of_splits": expected,
        "number_of_weight_combinations": 5151,
        "pbo": pbo,
        "pbo_pct": 100 * pbo,
        "median_rule": "out-of-subset rank/(N+1) <= 0.5",
        "tie_rule": "average ranks for tied scores; equal weight to tied in-subset winners",
        "cost_per_side": model["cost_per_side"],
        "position_change_threshold": model["position_change_threshold"],
        "configurations": [{"representation": r, "lookback": p, "sampling_method": methods[r]}
                           for r, p in configs],
        "test_partition_used": False,
        "limitations": [
            "The original training interval has already been used to choose the signals.",
            "This assesses grid winner selection, not the final average of rolling-window winners.",
            "Fixed-candidate continuous backtests retain historical position state across block boundaries.",
            "No leverage or financing is included because the original weights were trained unlevered.",
            "The splits reuse the same data and are not independent trials.",
        ],
    }
    output.mkdir()
    splits.to_csv(output / "pbo_splits.csv", index=False)
    hist.to_csv(output / "pbo_rank_histogram.csv", index=False)
    (output / "pbo_summary.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(10, 5))
    left = hist["left"].to_numpy()
    right = hist["right"].to_numpy()
    ax.bar(left * 100, hist["probability"] * 100,
           width=(right-left)*100, align="edge",
           color=np.where(right <= 0.5, "#bb5147", "#2668b8"),
           edgecolor="white", linewidth=0.6)
    ax.axvline(50, color="black", linestyle="--", label="Median")
    ax.set(xlim=(0, 100), xlabel="Winner's rank on the other half (percentile; higher is better)",
           ylabel="Percentage of selections", title=f"Weight-search PBO: {pbo:.2%}")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "pbo_histogram.png", dpi=180)
    plt.close(fig)
    print(f"\nProbability of Backtest Overfitting: {pbo:.2%}")
    print(f"Results: {output.resolve()}")
    print("Conditional weight-search diagnostic only; the final averaged strategy is not tested directly.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?")
    args = parser.parse_args()
    run_pbo(args.run_folder)
