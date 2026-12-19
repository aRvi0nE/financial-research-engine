"""Signal redundancy analysis for a completed financial-research-engine run.

Place this file in research/ and run:
    python -m research.correlation
or:
    python -m research.correlation results/<run-folder>

Uses the exact common training CUSUM sample already exported by the engine.
No data resampling, bootstrap, trading simulation, or weight optimisation.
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


def latest_run(root: str | Path = "results") -> Path:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"No results directory: {root}")
    completed = sorted(p for p in root.iterdir()
                       if p.is_dir() and (p / "summary.json").is_file())
    if not completed:
        raise FileNotFoundError("No completed research run under results/.")
    return completed[-1]


def run_correlation(run_dir: str | Path | None = None) -> pd.DataFrame:
    folder = latest_run() if run_dir is None else Path(run_dir)
    summary = json.loads((folder / "summary.json").read_text())
    if summary.get("holdout", {}).get("analysed") is not False:
        raise ValueError("This is not a verified training-only research run.")

    results = pd.read_csv(
        folder / "predictive_power_results.csv",
        dtype={"representation": str, "lookback": str},
    )
    X = pd.read_csv(folder / "features.csv", header=[0, 1], index_col=0)

    if not X.columns.is_unique or not X.index.is_unique:
        raise ValueError("Duplicate signal columns or event timestamps.")
    if len(X) != summary["observations"]:
        raise ValueError("features.csv does not match the tested observation count.")
    if not np.isin(X.to_numpy(dtype=float), [-1, 1]).all():
        raise ValueError("Expected complete +1/-1 signal states at the common events.")

    alpha = float(summary["alpha"])
    significant = results.loc[
        (results["adjusted_p"] < alpha) & (results["difference_pct"] > 0),
        ["representation", "lookback", "return_horizon_days"]
    ]
    passing = set(zip(significant["representation"], significant["lookback"]))
    print(f"Completed run: {folder.resolve()}")
    print(f"Significant unique signals: {len(passing)} / {X.shape[1]}")

    if not passing:
        print("No signals passed the training screen. No correlation matrix.")
        return pd.DataFrame()

    missing = passing.difference(X.columns.to_list())
    if missing:
        raise ValueError(f"Significant signals missing from features.csv: {sorted(missing)}")

    # Parameter order follows the original predefined search. Group the
    # candle representations of each parameter together for visual comparison.
    params = {str(p): i for i, p in enumerate(summary["parameters"])}
    representations = {
        str(r): i for i, r in enumerate(dict.fromkeys(X.columns.get_level_values(0)))
    }
    selected = sorted(passing, key=lambda pair: (
        params.get(pair[1], len(params)),
        representations.get(pair[0], len(representations)),
        pair,
    ))
    states = X.loc[:, selected].astype(float)
    names = [f"{representation} | {parameter}" for representation, parameter in selected]
    states.columns = names
    if (states.nunique(axis=0) < 2).any():
        raise ValueError("A selected signal is constant; its correlation is undefined.")

    # Pearson correlation of the binary signal states on the shared events.
    # This is not correlation between trading P&Ls.
    corr = states.corr(method="pearson")
    corr.to_csv(folder / "correlation_matrix.csv", float_format="%.8f")

    # Export each eligible configuration once, keeping the passing horizons.
    passing_horizons = significant.groupby(
        ["representation", "lookback"], sort=False
    )["return_horizon_days"].apply(lambda h: ", ".join(map(str, sorted(set(h)))))
    pd.DataFrame([
        {"representation": r, "lookback": p,
         "significant_return_horizons_days": passing_horizons.loc[(r, p)]}
        for r, p in selected
    ]).to_csv(folder / "significant_signals.csv", index=False)

    n = len(selected)
    size = min(22, max(7, 0.30 * n + 4))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1,
                   interpolation="nearest", aspect="equal")
    # Keep large matrices readable; the CSV contains every exact pair.
    step = max(1, int(np.ceil(n / 35)))
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks, [names[i] for i in ticks], rotation=90, fontsize=8)
    ax.set_yticks(ticks, [names[i] for i in ticks], fontsize=8)
    if n <= 16:
        for i in range(n):
            for j in range(n):
                v = corr.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > 0.65 else "black")
    fig.colorbar(im, ax=ax, shrink=0.76, label="Pearson correlation")
    ax.set_title(f"Significant signal correlations | {n} signals, {len(states):,} common training events")
    fig.tight_layout()
    fig.savefig(folder / "correlation_matrix.png", dpi=180)
    plt.close(fig)

    print(f"Common training CUSUM events: {len(states):,}")
    print("Saved correlation_matrix.csv, correlation_matrix.png, significant_signals.csv")
    return corr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", help="Completed run folder (default: newest under results/)")
    args = parser.parse_args()
    run_correlation(args.run_folder)
