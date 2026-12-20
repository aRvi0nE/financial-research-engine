"""Plot and identify two-dimensional plateaus from saved Hawkes test results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

from research.general.plateaus import rectangular_plateaus, midpoint_index
from research.general.protocol import ALPHA, MIN_PLATEAU
from research.volatility_targets import HORIZONS
from strategies.hawkes_volatility import FREQUENCIES, ATR_DAYS, HALF_LIVES, parameter_grid

KEYS = ["candle", "atr_days", "half_life", "future_window"]
COLUMNS = ["candle", "future_window", "atr_first_days", "atr_last_days",
           "half_life_first", "half_life_last", "passing_grid_points",
           "selected_atr_days", "selected_half_life"]


def _validate(frame):
    required = set(KEYS + ["hawkes_effect", "incremental_effect", "hawkes_p",
                           "incremental_p", "hawkes_status", "incremental_status"])
    if not required <= set(frame.columns):
        raise ValueError("Expected original Hawkes predictive_power.csv.")
    expected = {(f, a, h, w) for f,a,h in parameter_grid() for w in HORIZONS}
    actual = set(frame[KEYS].itertuples(index=False, name=None))
    if actual != expected or len(frame) != len(expected):
        raise ValueError("Incomplete, duplicated or mismatched parameter grid.")
    # Reconstruct eligibility from the saved statistical tests, without
    # relying on CSV string-to-boolean conversion.
    frame = frame.copy()
    frame["passed"] = ((frame.hawkes_status == "TESTED")
                       & (frame.incremental_status == "TESTED")
                       & (frame.hawkes_p < ALPHA) & (frame.incremental_p < ALPHA)
                       & (frame.hawkes_effect > 0) & (frame.incremental_effect > 0))
    return frame


def _grid_plateaus(passed, freq, horizon):
    half_hours = [pd.Timedelta(h)/pd.Timedelta(hours=1) for h in HALF_LIVES]
    for r0,r1,c0,c1 in rectangular_plateaus(passed, min_points=MIN_PLATEAU):
        r = midpoint_index(ATR_DAYS,r0,r1)
        c = midpoint_index(half_hours,c0,c1)
        yield (r0,r1,c0,c1,r,c), dict(
            candle=freq, future_window=horizon,
            atr_first_days=ATR_DAYS[r0],atr_last_days=ATR_DAYS[r1],
            half_life_first=HALF_LIVES[c0],half_life_last=HALF_LIVES[c1],
            passing_grid_points=(r1-r0+1)*(c1-c0+1),
            selected_atr_days=ATR_DAYS[r], selected_half_life=HALF_LIVES[c])


def identify_plateaus(report):
    """Same selection rule as the heatmaps, without plotting."""
    frame = _validate(report)
    rows = []
    for horizon in HORIZONS:
        for freq in FREQUENCIES:
            d = frame.loc[(frame.future_window == horizon)&(frame.candle == freq)]
            mask = d.pivot(index="atr_days",columns="half_life",values="passed")
            passed = mask.reindex(index=ATR_DAYS,columns=HALF_LIVES).eq(True).to_numpy(dtype=bool)
            rows.extend(row for _,row in _grid_plateaus(passed,freq,horizon))
    return pd.DataFrame(rows,columns=COLUMNS)


def analyse_plateaus(folder):
    folder = Path(folder)
    frame = _validate(pd.read_csv(folder / "predictive_power.csv"))
    rows = []
    for horizon in HORIZONS:
        sub = frame.loc[frame.future_window == horizon]
        values = sub.incremental_effect.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        vmax = max(1e-12, float(np.max(np.abs(finite)))) if len(finite) else 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#e3e3e3")
        fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
        for ax, freq in zip(axes.flat, FREQUENCIES):
            d = sub.loc[sub.candle == freq]
            effects = d.pivot(index="atr_days", columns="half_life", values="incremental_effect")
            effect = effects.reindex(index=ATR_DAYS, columns=HALF_LIVES).to_numpy(dtype=float)
            flags = d.pivot(index="atr_days", columns="half_life", values="passed")
            passed = flags.reindex(index=ATR_DAYS, columns=HALF_LIVES).eq(True).to_numpy(dtype=bool)
            im = ax.imshow(effect, cmap=cmap, norm=norm, aspect="auto")
            ax.set_title(freq + " candles")
            ax.set_xticks(range(len(HALF_LIVES)), HALF_LIVES, rotation=45, ha="right")
            ax.set_yticks(range(len(ATR_DAYS)), ATR_DAYS)
            ax.set_xlabel("Half-life")
            ax.set_ylabel("ATR duration (days)")
            for r, c in np.ndindex(effect.shape):
                if np.isfinite(effect[r,c]):
                    color = "white" if abs(effect[r,c]) > .65*vmax else "black"
                    ax.text(c,r,f"{effect[r,c]:.2f}",ha="center",va="center",fontsize=8,color=color)
                if passed[r,c]:
                    # Outline passing cells independently of effect colour.
                    ax.add_patch(Rectangle((c-.46,r-.46),.92,.92,fill=False,
                                           edgecolor="#159447",linewidth=1.5))
            for (r0,r1,c0,c1,r,c), row in _grid_plateaus(passed,freq,horizon):
                ax.add_patch(Rectangle((c0-.49,r0-.49),c1-c0+.98,r1-r0+.98,
                                       fill=False,edgecolor="black",linewidth=2,linestyle="--"))
                ax.plot(c+.32,r-.32,marker="*",color="black",markersize=7)
                rows.append(row)
        axes.flat[-1].axis("off")
        fig.colorbar(im, ax=list(axes.flat[:len(FREQUENCIES)]), shrink=.85,
                     label="Incremental slope per SD of Hawkes")
        fig.suptitle(f"{horizon} future volatility | green: both tests pass; "
                     f"dashed black: plateau; star: midpoint", fontsize=13)
        fig.savefig(folder / f"plateau_{horizon}.png", dpi=170)
        plt.close(fig)
    result = pd.DataFrame(rows, columns=COLUMNS)
    result.to_csv(folder / "plateaus.csv", index=False)
    print(f"Plateaus: {len(result)} | results: {folder.resolve()}", flush=True)
    return result
