"""Return-difference plots; dots mark adjusted p-values below 0.05."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(results, parameters, output_dir, *, duration_parameters, alpha):
    """Render the whole bank and the original Donchian plateau detail ranges."""
    output_dir = Path(output_dir)
    labels = [str(p) for p in parameters]
    frame = results.copy()
    if duration_parameters:
        frame["x"] = pd.to_timedelta(frame["lookback"]).dt.total_seconds() / 86400
        xlabel = "Lookback (days)"
    else:
        # Generic parameters need not be numeric or time durations.
        mapping = {label: i for i, label in enumerate(labels)}
        frame["x"] = frame["lookback"].map(mapping)
        xlabel = "Strategy parameter"

    def draw(subset, filename, xlim=None):
        horizons = sorted(frame["return_horizon_days"].unique())
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
        for ax, horizon in zip(axes.flat, horizons):
            part = subset.loc[subset["return_horizon_days"] == horizon]
            for representation, group in part.groupby("representation"):
                group = group.sort_values("x")
                line, = ax.plot(group["x"], group["difference_pct"], label=representation)
                significant = group.loc[group["adjusted_p"] < alpha]
                ax.scatter(significant["x"], significant["difference_pct"], color=line.get_color(), s=30)
            ax.axhline(0, color="grey", linestyle="--")
            ax.set_title(f"{horizon}-day future returns")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Return difference (percentage points)")
            ax.grid(alpha=0.25)
            if xlim:
                ax.set_xlim(*xlim)
            if not duration_parameters:
                step = max(1, int(np.ceil(len(labels) / 12)))
                ticks = list(range(0, len(labels), step))
                ax.set_xticks(ticks, [labels[i] for i in ticks], rotation=30, ha="right")
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

    draw(frame, "predictive_power.png")
    if duration_parameters:
        for low, high in ((2, 11), (150, 365)):
            region = frame.loc[frame["x"].between(low, high)]
            if not region.empty:
                draw(region, f"plateau_{low}_{high}d.png", (low, high))
