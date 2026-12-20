"""Original Donchian predictive-power study on NQ. Development prefix only."""
import argparse
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research.futures_candles import active_quote_minutes, quote_covered_time_bars
from research.general.fixed_grid_screen import run_fixed_grid_screen
from research.general import protocol as p
from strategies.donchian_nasdaq import strategy

DEFAULT_DATA = "~/nasdaq_continuous/NQ/NQ_1m.csv"
DEFAULT_CUTOFF = "2023-07-28T06:50:24Z"
DEFAULT_RAW = "~/nasdaq_raw"


def read_development(file,cutoff):
    """Use only the original chronological CSV trade closes before cutoff."""
    chunks=[]
    with pd.read_csv(file,usecols=["timestamp","close","volume"],chunksize=250_000) as reader:
        for chunk in reader:
            t=pd.DatetimeIndex(pd.to_datetime(chunk.timestamp,utc=True,errors="raise")).as_unit("ns")
            before=t<cutoff
            if not len(t) or t.hasnans:
                raise ValueError("Missing or invalid timestamps.")
            if not t.is_monotonic_increasing or t.has_duplicates:
                raise ValueError("Input must be chronological and unique.")
            d=chunk.loc[before,["close","volume"]].copy()
            d.index=t[before].rename("timestamp")
            if len(d):
                chunks.append(d)
            if not before.all():
                break
    if not chunks:
        raise ValueError("No development rows.")
    frame=pd.concat(chunks).astype(float)
    if (not frame.index.is_monotonic_increasing or frame.index.has_duplicates
        or not frame.index.equals(frame.index.floor("min"))
        or not np.isfinite(frame.to_numpy()).all()
        or (frame.close<=0).any() or (frame.volume<0).any()
        or (frame.index>=cutoff).any()):
        raise ValueError("Invalid development prefix.")
    return frame


def completed_closes(history,frequency,*,quotes):
    # Quote coverage is evidence only; close and volume remain real trades.
    if pd.Timedelta(frequency)==pd.Timedelta("1min"):
        return history.close.copy()
    return quote_covered_time_bars(history,frequency,quotes=quotes).close.dropna()


def plot_results(results,plateaus,out,day_label="calendar days", *, strategy_label="NQ",
                 effect_label="Bullish − bearish"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for horizon, data in results.groupby("return_horizon_days",sort=False):
        frequencies=list(data.representation.unique())
        fig,axes=plt.subplots(len(frequencies),1,figsize=(11,2.4*len(frequencies)),sharex=True)
        for ax,frequency in zip(np.atleast_1d(axes),frequencies):
            d=data.loc[data.representation==frequency].sort_values("parameter_coordinate")
            x=d.parameter_coordinate/24
            ax.plot(x,d.effect_pct,label=effect_label,color="#396a9d",lw=1.2)
            passed=d.eligible
            ax.scatter(x[passed],d.effect_pct[passed],s=22,color="#138344",zorder=3,label="Adjusted p < 0.05")
            for row in plateaus:
                if row["representation"]!=frequency or row["return_horizon_days"]!=horizon:
                    continue
                a=float(pd.Timedelta(row["first_parameter"])/pd.Timedelta("1d"))
                b=float(pd.Timedelta(row["last_parameter"])/pd.Timedelta("1d"))
                ax.axvspan(a,b,color="#138344",alpha=.12)
                chosen=d.loc[d.parameter==row["candidate_id"]]
                ax.scatter(chosen.parameter_coordinate/24,chosen.effect_pct,marker="*",s=105,color="black",zorder=4)
            ax.axhline(0,color="gray",lw=.8)
            ax.set_ylabel(frequency+"\nEffect (pp)")
            ax.grid(alpha=.18)
        axes=np.atleast_1d(axes)
        axes[0].legend(loc="best",fontsize=8)
        axes[-1].set_xlabel(f"Lookback ({day_label})")
        fig.suptitle(f"{strategy_label} development — {horizon} {day_label} future return | green: significant; star: plateau representative")
        fig.tight_layout()
        fig.savefig(out/f"predictive_{horizon}d.png",dpi=150)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DEFAULT_DATA)
    parser.add_argument("--raw",default=DEFAULT_RAW)
    parser.add_argument("--output",default="results")
    args=parser.parse_args()
    file=Path(args.data).expanduser()
    cutoff=pd.Timestamp(DEFAULT_CUTOFF)
    minute=read_development(file,cutoff)
    print(f"Development only: {minute.index[0]} -> {minute.index[-1]}; exclusive holdout {cutoff}",flush=True)
    quotes=active_quote_minutes(Path(args.raw).expanduser(),file.parent,minute.index[0],minute.index[-1])
    out=Path(args.output)/("donchian_nq_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    spec=strategy()
    print(f"Fixed grid: {len(spec.sweeps[0].values)} lookbacks, {len(spec.frequencies)} representations.",flush=True)
    info,results,plateaus=run_fixed_grid_screen(
        minute.reset_index(),spec,out,horizons=p.HORIZONS,
        calibration_fraction=p.CALIBRATION_FRACTION,adaptive_days=p.ADAPTIVE_DAYS,
        cusum_span=p.CUSUM_SPAN,cusum_threshold=p.CUSUM_THRESHOLD,
        n_boot=p.N_BOOT,random_state=p.RANDOM_STATE,alpha=p.ALPHA,
        min_plateau=p.MIN_PLATEAU,correlation_threshold=p.CORRELATION,
        time_builder=partial(completed_closes,quotes=quotes))
    info.update(source=str(file),development_start=str(minute.index[0]),
                development_end=str(minute.index[-1]),exclusive_holdout_cutoff=DEFAULT_CUTOFF,
                development_rows=len(minute),lookbacks=list(spec.sweeps[0].labels),
                time_bar_policy="All constituent minutes Last or positive active-contract bid/ask; >=1 Last. No synthetic price/volume.",
                volume_bar_policy="Original sequential observed source volume; trailing target counts use covered time bars.",
                target_policy="Exact observed Last endpoint at all calendar-day horizons; no filling.",
                notes=["Futures sessions can remove exact endpoints; see annual coverage.",
                       "The fixed grid was already densified, not adaptively chosen on NQ.",
                       "Minute quotes indicate feed activity, not verification of trade completeness.",
                       "No futures execution, costs, weight fitting or holdout performance in this stage."])
    (out/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    plot_results(results,plateaus,out)
    print(f"Status: {info['status']} | family p: {info['family_p']} | significant: {info['significant']} | plateaus: {info['plateaus']} | representatives: {info['representatives']}",flush=True)
    if info["reason"]:
        print(info["reason"],flush=True)
    print("Results:",out.resolve(),flush=True)

if __name__=="__main__":
    main()
