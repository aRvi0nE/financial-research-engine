"""Direct rolling-window optimisation and averaging of three forecast weights.

Run from the project root:
    python -m research.weight_training
or specify a previously completed training run:
    python -m research.weight_training results/<run-folder>

No holdout prices, new predictive-power tests, or CUSUM trading rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from main import STRATEGY
from research import sampling
from research.data import load_data
from research.prices import validate_prices
from research.correlation import latest_run

# The three representative configurations chosen from the training plateaus.
# Parameter strings must match the earlier predictive-power CSV exactly.
CONFIGURATIONS = (("4h", "84h"), ("5min", "180h"), ("4h", "5280h"))

# Frozen to match the previous direct-weight search.
WINDOW_DAYS = 234
FEE_PER_SIDE = 0.00105
POSITION_THRESHOLD = 0.05
ALPHA = 0.05


def _check_inputs(folder: Path, summary: dict, configurations):
    if summary.get("holdout", {}).get("analysed") is not False:
        raise ValueError("Select a completed training-only run.")
    if summary["strategy"] != getattr(STRATEGY, "__name__", type(STRATEGY).__name__):
        raise ValueError("STRATEGY in main.py does not match the selected research run.")
    results = pd.read_csv(folder / "predictive_power_results.csv",
                          dtype={"representation": str, "lookback": str})
    passing = results.loc[(results["adjusted_p"] < ALPHA) &
                          (results["difference_pct"] > 0)]
    accepted = set(zip(passing["representation"], passing["lookback"]))
    if len(configurations) != 3 or len(set(configurations)) != 3:
        raise ValueError("This search requires three distinct configurations.")
    if not set(configurations).issubset(accepted):
        raise ValueError(f"Configurations did not pass the training screen: "
                         f"{set(configurations)-accepted}")
    if not (folder / "train.csv").is_file():
        raise FileNotFoundError("This run must have saved train.csv.")
    if not shutil.which("g++"):
        raise RuntimeError("Install the C++ compiler in WSL: sudo apt install g++")


def _prepare(folder: Path, summary: dict, configurations):
    # Reconstruct only the sampling representations needed for the search.
    # This is the SAME original frozen ranking; there is no new significance test.
    train = load_data(folder / "train.csv")
    meta = summary["training"]
    if (len(train) != meta["rows"] or
            train.timestamp.iloc[0] != pd.Timestamp(meta["start"]) or
            train.timestamp.iloc[-1] != pd.Timestamp(meta["end"]) or
            train.timestamp.iloc[-1] >= pd.Timestamp(meta["exclusive_cutoff"])):
        raise ValueError("train.csv does not match the recorded training partition.")

    frozen = summary["sampling"]
    frequencies = tuple(dict.fromkeys(r for r, _ in configurations))
    ranking, bars = sampling.rank_sampling(
        train, frequencies=frequencies,
        calibration_fraction=frozen["calibration_fraction"],
        adaptive_days=frozen["adaptive_days"], return_bars=True
    )
    for key in ("calibration_start", "calibration_end", "evaluation_end"):
        if ranking.attrs[key] != frozen[key]:
            raise ValueError(f"Sampling interval differs from research run: {key}")
    for r in frequencies:
        if ranking.attrs["selected_methods"][r] != frozen["selected_methods"][r]:
            raise ValueError(f"Selected sampling method changed for {r}.")

    times = pd.DatetimeIndex(train.timestamp).as_unit("ns")
    raw_close = train["close"].to_numpy(dtype=float)
    if not np.isfinite(raw_close).all() or (raw_close <= 0).any():
        raise ValueError("Training prices must be finite and positive.")

    # Verify the reconstructed states against the exact earlier CUSUM features.
    # The trading simulation below uses continuous states, NOT these sparse events.
    prior = pd.read_csv(folder / "features.csv", header=[0, 1], index_col=0)
    prior_times = pd.DatetimeIndex(pd.to_datetime(prior.index, utc=True)).as_unit("ns")
    if len(prior) != summary["observations"]:
        raise ValueError("features.csv does not match the earlier test.")
    code = np.zeros(len(times), dtype=np.uint8)
    available = np.ones(len(times), dtype=bool)

    for k, (representation, parameter) in enumerate(configurations):
        if representation not in bars:
            raise ValueError(f"Unavailable sampling representation: {representation}")
        close = validate_prices(bars[representation])
        state = STRATEGY(close, parameter)
        if not isinstance(state, pd.Series) or not state.index.equals(close.index):
            raise ValueError("Strategy must return a Series on the completed bar index.")
        values = state.to_numpy(dtype=float)
        if not (np.isnan(values) | np.isin(values, [-1, 1])).all():
            raise ValueError("Only directional +1/-1 forecasts are supported.")
        index = state.index.as_unit("ns")
        at_event = index.searchsorted(prior_times, side="right") - 1
        if (at_event < 0).any() or not np.array_equal(
            values[at_event], prior[(representation, parameter)].to_numpy(dtype=float)
        ):
            raise ValueError(f"Reconstructed signals differ from prior research: {(representation, parameter)}")

        # Execute on the next raw minute close after the signal is available.
        # side="left" excludes any strategy bar completed at the execution timestamp.
        pos = index.searchsorted(times, side="left") - 1
        aligned = np.full(len(times), np.nan)
        known = pos >= 0
        aligned[known] = values[pos[known]]
        available &= np.isfinite(aligned)
        code |= ((aligned == 1).astype(np.uint8) << k)

    # Start on the first complete UTC day after all three signals are known.
    valid = np.flatnonzero(available)
    if not len(valid):
        raise ValueError("No common signal warm-up period.")
    start = times[valid[0]].ceil("D")
    end = pd.Timestamp(frozen["evaluation_end"])
    use = (times > start) & (times <= end)
    if start >= end or not use.any():
        raise ValueError("No common complete trading days after warm-up.")
    if not available[use].all():
        raise ValueError("Signals become undefined after initial warm-up.")

    # Midnight close belongs to the UTC day that just finished.
    day = ((times[use] - pd.Timedelta(nanoseconds=1)).normalize() - start).days.to_numpy(dtype=np.int32)
    nd = int((end-start)/pd.Timedelta(days=1))
    if nd < WINDOW_DAYS:
        raise ValueError(f"Only {nd} days after warm-up; require {WINDOW_DAYS}.")
    price = raw_close[use]
    gross = np.ones(len(price), dtype=np.float64)
    gross[1:] = price[1:] / price[:-1]
    selected_methods = {r: frozen["selected_methods"][r] for r in frequencies}
    return start, end, nd, gross, day, code[use], selected_methods


def train_weights(run_folder=None, configurations=CONFIGURATIONS):
    folder = latest_run() if run_folder is None else Path(run_folder)
    summary = json.loads((folder / "summary.json").read_text())
    configurations = tuple(tuple(p) for p in configurations)
    _check_inputs(folder, summary, configurations)
    output = folder / "weight_training"
    if (output / "final_weights.json").exists():
        raise FileExistsError(f"Weights already trained in {output}; preserve that result or rename the folder.")

    print(f"Training weights from {folder.resolve()}", flush=True)
    print("Reconstructing continuous training signals using original sampling methods...", flush=True)
    start, end, nd, gross, day, code, methods = _prepare(folder, summary, configurations)
    print(f"{start.date()} to {end.date()} (end exclusive day), {nd:,} days, "
          f"{len(gross):,} observed minute closes", flush=True)

    # Compile a small C++ numerical worker; use no additional Python packages.
    # Temporary executable/input are removed automatically.
    source = Path(__file__).with_name("_weight_search.cpp")
    with tempfile.TemporaryDirectory(prefix="financial_weights_") as tmp:
        tmp = Path(tmp)
        exe = tmp / "search"
        binary = tmp / "input.bin"
        raw_results = tmp / "windows.csv"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp",
                        str(source), "-o", str(exe)], check=True)
        with binary.open("wb") as file:
            np.asarray([len(gross), nd], dtype="<i8").tofile(file)
            np.asarray(gross, dtype="<f8").tofile(file)
            np.asarray(day, dtype="<i4").tofile(file)
            np.asarray(code, dtype="u1").tofile(file)
        subprocess.run([str(exe), str(binary), str(raw_results), str(WINDOW_DAYS),
                        str(FEE_PER_SIDE), str(POSITION_THRESHOLD)], check=True)
        windows = pd.read_csv(raw_results)

    weight_cols = [f"weight_{r}_{p}" for r, p in configurations]
    windows = windows.rename(columns=dict(zip(["weight_1", "weight_2", "weight_3"], weight_cols)))
    weights = windows[weight_cols].to_numpy(dtype=float)
    if (len(windows) != nd-WINDOW_DAYS+1 or not np.isfinite(weights).all()
        or not np.allclose(weights.sum(axis=1), 1.0) or (weights < 0).any()):
        raise RuntimeError("Invalid weight search output.")
    final = weights.mean(axis=0)
    windows.insert(0, "start", start + pd.to_timedelta(windows.pop("start_day"), unit="D"))
    windows.insert(1, "end", start + pd.to_timedelta(windows.pop("end_day"), unit="D"))

    result = {
        "strategy": summary["strategy"],
        "training_run": folder.name,
        "training_cutoff": summary["training"]["exclusive_cutoff"],
        "simulation_start": start.isoformat(),
        "simulation_end": end.isoformat(),
        "days": nd,
        "window_days": WINDOW_DAYS,
        "window_step_days": 1,
        "number_of_windows": len(windows),
        "weight_grid_step": 0.01,
        "weight_grid_combinations": 5151,
        "cost_per_side": FEE_PER_SIDE,
        "position_change_threshold": POSITION_THRESHOLD,
        "position_rule": "long/cash; sum of weights of bullish signals",
        "execution_rule": "next observed minute close after completed signal",
        "window_objective": "annualized net daily Sharpe, zero risk-free rate",
        "window_simulation": "rolling slices of continuous candidate backtests, final liquidation",
        "weights": [
            {"representation": r, "sampling_method": methods[r],
             "parameter": p, "weight": float(w)}
            for (r, p), w in zip(configurations, final)
        ],
        "holdout_analysed": False
    }
    output.mkdir(exist_ok=True)
    windows.to_csv(output / "weight_windows.csv", index=False)
    (output / "final_weights.json").write_text(json.dumps(result, indent=2)+"\n")
    print("\nFinal averaged weights:")
    for (r, p), w in zip(configurations, final):
        print(f"  {r} / {p}: {w:.4%}")
    print(f"Weight-training results: {output.resolve()}")
    print("Holdout remains untouched.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", help="Completed training run (default: latest)")
    args = parser.parse_args()
    train_weights(args.run_folder)
