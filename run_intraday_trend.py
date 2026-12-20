"""Run initial predictive-power screen; no trading simulation or holdout."""
import argparse
import numpy as np
import pandas as pd
from research.general.signal_study import load_training, run_signal_study
from strategies.intraday_trend import study_spec, ORIGINAL, BASE_PERIODS


def plots(out,tests,plateaus,spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    speeds=list(spec.axes["speed"])
    ers=list(spec.axes["er_threshold"])
    noise=list(spec.axes["noise_sessions"])
    reps=list(spec.representations)
    for h in spec.return_windows:
        subset=tests[tests.future_window.eq(h)]
        values=subset.effect_pct.to_numpy()
        top=np.max(np.abs(values[np.isfinite(values)])) if np.isfinite(values).any() else 1.
        top=max(top,1e-10)
        fig,axs=plt.subplots(len(reps),len(noise),figsize=(17,9),layout="constrained",squeeze=False)
        for i,r in enumerate(reps):
            for j,n in enumerate(noise):
                ax=axs[i,j]
                s=subset.loc[subset.representation.eq(r)&subset.noise_sessions.eq(n)]
                z=s.pivot(index="er_threshold",columns="speed",values="effect_pct").reindex(index=ers,columns=speeds)
                ok=s.pivot(index="er_threshold",columns="speed",values="significant_positive").reindex(index=ers,columns=speeds)
                im=ax.imshow(z.to_numpy(dtype=float),cmap="RdBu",vmin=-top,vmax=top,aspect="auto")
                for y,x in np.ndindex(z.shape):
                    v=z.iloc[y,x]
                    if np.isfinite(v):
                        ax.text(x,y,f"{v:.2f}",ha="center",va="center",fontsize=8,
                                color="white" if abs(v)>top*.65 else "black")
                    if bool(ok.iloc[y,x]):
                        ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,edgecolor="green",fill=False,lw=1.6))
                p=plateaus.loc[plateaus.representation.eq(r)&plateaus.future_window.eq(h)]
                for _,b in p.iterrows():
                    if b.noise_sessions_first<=n<=b.noise_sessions_last:
                        x0,x1=[speeds.index(b[f"speed_{a}"]) for a in ("first","last")]
                        y0,y1=[ers.index(b[f"er_threshold_{a}"]) for a in ("first","last")]
                        ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0+1,y1-y0+1,
                                               edgecolor="black",linestyle="--",fill=False,lw=1.5))
                        if n==b.noise_sessions_selected:
                            ax.plot(speeds.index(b.speed_selected)+.30,ers.index(b.er_threshold_selected)-.30,
                                    "k*",markersize=7)
                ax.set_xticks(range(len(speeds)),[f"{a:g}" for a in speeds])
                ax.set_yticks(range(len(ers)),[f"{a:g}" for a in ers])
                if i==0: ax.set_title(f"{n} prior sessions")
                if j==0: ax.set_ylabel(f"{r}\nER threshold")
                if i==len(reps)-1: ax.set_xlabel("Linked speed factor")
        fig.suptitle(f"{h} future return | green: significant; dashed: plateau; star: midpoint")
        fig.colorbar(im,ax=axs,label="Bullish minus bearish mean return (percentage points)",shrink=.8)
        fig.savefig(out/f"predictive_{h}.png",dpi=160)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="results/20261218T013640_689659Z",
                        help="Original split directory, or raw minute CSV")
    parser.add_argument("--cutoff",help="Original exclusive training cutoff, only for raw CSV")
    parser.add_argument("--timestamp-unit",choices=["s","ms","us","ns"])
    parser.add_argument("--output-dir",default="results")
    args=parser.parse_args()
    minute,cutoff=load_training(args.data,cutoff=args.cutoff,timestamp_unit=args.timestamp_unit,
                                fields=("open","high","low","close"))
    if ((minute.high<minute[["open","close"]].max(axis=1))|
        (minute.low>minute[["open","close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC candles.")
    print(f"Training: {minute.index[0]} to {minute.index[-1]} | cutoff: {cutoff}",flush=True)
    spec=study_spec()
    out,tests,plateaus=run_signal_study(minute,spec,output_dir=args.output_dir,metadata={
        "training_start":str(minute.index[0]),"training_end":str(minute.index[-1]),
        "exclusive_cutoff":str(cutoff),"holdout_analysed":False,
        "base_periods":dict(zip(("ema","breakout","er"),BASE_PERIODS)),
        "session":"09:30 NY weekdays; include holidays",
        "entry_window":"09:40–15:00 NY inclusive","latest_target":"15:55 NY inclusive",
        "noise":"prior sessions, previous weekday 16:00 close gap adjustment",
        "trend_history":"continuous BTC time bars",
    })
    original=tests.loc[tests.representation.eq("5min")]
    for field,value in ORIGINAL.items():
        original=original.loc[original[field].eq(value)]
    print("\nOriginal parameters (reference only):")
    print(original[["future_window","bullish_count","bearish_count","effect_pct",
                    "adjusted_p","significant_positive"]].to_string(index=False))
    original.to_csv(out/"original_parameters.csv",index=False)
    plots(out,tests,plateaus,spec)


if __name__=="__main__":
    main()
