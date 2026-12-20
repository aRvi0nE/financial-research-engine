"""One automatic NQ refinement round with chronological development confirmation."""
from pathlib import Path
import argparse
import importlib.metadata
import pandas as pd
import numpy as np

from research.general.signal_study import load_training
from research.general.parameter_refinement import run_refined_study
from strategies.intraday_trend_nasdaq import study_spec, refinement_spec
from run_nasdaq_intraday import DEFAULT_CUTOFF, DEFAULT_DATA
from run_intraday_trend import plots


def confirmation_plots(out, tests, plateaus, axes):
    """Plot only searched regions; untested cells stay gray."""
    if tests.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    # Plotting policy is strategy-specific, statistical machinery isn't.
    for (r,h),group in tests.groupby(["representation","future_window"],sort=True):
        xs=[v for v in axes["speed"] if group.speed.min()<=v<=group.speed.max()]
        ys=[v for v in axes["er_threshold"] if group.er_threshold.min()<=v<=group.er_threshold.max()]
        ns=sorted(group.noise_sessions.unique())
        ncol=min(4,len(ns)); nrow=int(np.ceil(len(ns)/ncol))
        fig,axs=plt.subplots(nrow,ncol,figsize=(4.8*ncol,4.2*nrow),
                              layout="constrained",squeeze=False)
        finite=group.effect_pct.dropna().abs()
        scale=max(float(finite.max()) if len(finite) else 0.,1e-8)
        cmap=plt.get_cmap("RdBu").copy(); cmap.set_bad("#d7d7d7")
        p=plateaus[(plateaus.representation==r)&(plateaus.future_window==h)]
        for ax,n in zip(axs.ravel(),ns):
            sub=group[group.noise_sessions==n]
            z=sub.pivot(index="er_threshold",columns="speed",values="effect_pct").reindex(index=ys,columns=xs)
            ok=sub.pivot(index="er_threshold",columns="speed",values="significant_positive").reindex(index=ys,columns=xs)
            im=ax.imshow(z.to_numpy(dtype=float),cmap=cmap,vmin=-scale,vmax=scale,aspect="auto",origin="lower")
            for y,x in np.ndindex(z.shape):
                v=z.iloc[y,x]
                if np.isfinite(v) and len(xs)*len(ys)<=225:
                    ax.text(x,y,f"{v:.2f}",ha="center",va="center",fontsize=6,
                            color="white" if abs(v)>scale*.65 else "black")
                if pd.notna(ok.iloc[y,x]) and bool(ok.iloc[y,x]):
                    ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,edgecolor="green",fill=False,lw=1.5))
            for q in p.itertuples(index=False):
                if q.noise_sessions_first<=n<=q.noise_sessions_last:
                    x0,x1=xs.index(q.speed_first),xs.index(q.speed_last)
                    y0,y1=ys.index(q.er_threshold_first),ys.index(q.er_threshold_last)
                    ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0+1,y1-y0+1,
                                           edgecolor="black",linestyle="--",fill=False,lw=1.4))
                    if n==q.noise_sessions_selected:
                        ax.plot(xs.index(q.speed_selected)+.25,ys.index(q.er_threshold_selected)+.25,
                                marker="*",color="black",markersize=7)
            ax.set_title(f"{n} prior sessions")
            ax.set_xticks(range(len(xs)),[f"{a:g}" for a in xs],rotation=55,fontsize=8)
            ax.set_yticks(range(len(ys)),[f"{a:g}" for a in ys],fontsize=8)
            ax.set_xlabel("Linked speed factor"); ax.set_ylabel("ER threshold")
        for ax in axs.ravel()[len(ns):]:
            ax.set_visible(False)
        fig.suptitle(f"{r} candles — {h} forecast — chronological confirmation\n"
                     "Green: globally significant; dashed: plateau; star: midpoint; gray: unavailable")
        fig.colorbar(im,ax=[a for a in axs.ravel() if a.get_visible()],
                     label="Bullish minus bearish mean return (percentage points)",shrink=.8)
        fig.savefig(out/f"confirmation_{r}_{h}.png",dpi=150)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DEFAULT_DATA)
    parser.add_argument("--cutoff",default=DEFAULT_CUTOFF)
    parser.add_argument("--output-dir",default="results")
    args=parser.parse_args()
    minute,cutoff=load_training(Path(args.data).expanduser(), cutoff=args.cutoff,
                               fields=("open","high","low","close"))
    if ((minute.high < minute[["open","close"]].max(axis=1)) |
        (minute.low > minute[["open","close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC candles.")
    print(f"NQ exclusive holdout cutoff: {cutoff}",flush=True)
    spec=study_spec(); ref=refinement_spec()
    out,discovery,confirmation,plateaus,axes=run_refined_study(
        minute,spec,ref,output_dir=args.output_dir,metadata={
            "source":str(Path(args.data).expanduser()),"exclusive_holdout_cutoff":str(cutoff),
            "calendar":"pandas_market_calendars NYSE (US cash-equity proxy)",
            "calendar_version":importlib.metadata.version("pandas_market_calendars")})
    disc_plateaus=pd.read_csv(out/"discovery_plateaus.csv")
    plots(out,discovery,disc_plateaus,spec)
    # Keep discovery files unmistakably separate from confirmed results.
    for path in out.glob("predictive_*.png"):
        path.rename(out/("discovery_"+path.name))
    confirmation_plots(out,confirmation,plateaus,axes)


if __name__=="__main__":
    main()
