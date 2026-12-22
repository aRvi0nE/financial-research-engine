"""Render documentation figure from one completed CLI demo run per control."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_control(root, name):
    runs = list((root / name).glob("engine_v3_*"))
    if len(runs) != 1:
        raise ValueError(f"{name}: expected exactly one run; found {len(runs)}")
    run = runs[0]
    summary = json.loads((run / "summary.json").read_text())
    if summary["status"] != "DEVELOPMENT_COMPLETE":
        raise ValueError(f"Incomplete demo: {run}")
    return run, pd.read_csv(run / "daily.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/images/synthetic_controls.png"))
    args = parser.parse_args()
    positive, pos_daily = load_control(args.demo_dir, "positive_control")
    _, neg_daily = load_control(args.demo_dir, "negative_control")
    fold = positive / "fold_01"
    confirmation = pd.read_csv(fold / "confirmation.csv")
    params = json.loads((fold / "refinement_parameters.json").read_text())
    confirmation["strength"] = confirmation.candidate_id.map(
        lambda c: params[c]["value"]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.1))
    blue, green, gray = "#265a8b", "#16816b", "#747c89"
    for (window, group), color in zip(confirmation.groupby("future_window"), [blue, green]):
        group = group.sort_values("strength")
        left.plot(group.strength, group.effect_pct, color=color, lw=2, label=f"{window} target")
        sig = group[group.significant_positive]
        left.scatter(sig.strength, sig.effect_pct, color=color, s=22, zorder=3)
    left.set(title="01  Confirmed local parameter region",
             xlabel="Forecast scaling parameter", ylabel="Predictive effect (percentage points)")
    left.legend(frameon=False, loc="best")
    for daily, color, label in [
        (pos_daily, blue, "Positive control"),
        (neg_daily, gray, "Constant forecast (cash)"),
    ]:
        right.plot(pd.to_datetime(daily.last_observed_utc), daily.strategy,
                   color=color, lw=2, label=label)
    right.axhline(1, color="#b1b8c0", lw=1, linestyle="--")
    right.set(title="02  Walk-forward execution", xlabel="Synthetic observation date",
              ylabel="Normalized equity, after modeled costs")
    right.legend(frameon=False, loc="upper left")
    right.tick_params(axis="x", labelrotation=25)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.title.set_fontweight("bold")
        ax.title.set_fontsize(11)
    fig.suptitle("Synthetic controls — deliberate predictability, not market evidence",
                 fontsize=14, fontweight="bold", y=.98)
    fig.tight_layout(rect=(0, 0, 1, .91))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
