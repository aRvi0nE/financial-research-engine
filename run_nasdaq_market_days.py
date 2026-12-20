"""Development only. Original Donchian grid evaluated in native-row market time."""
import argparse
from datetime import datetime,timezone
from functools import partial
from pathlib import Path
import json
import pandas as pd
from research.general import protocol as p
from research.general.fixed_grid_screen import run_fixed_grid_screen
from research.market_clock import to_market_prices
from research.market_sampling import rank_market_sampling
from strategies.donchian_market import strategy, inverse_strategy
from run_nasdaq_donchian import read_development,DEFAULT_DATA,DEFAULT_CUTOFF,plot_results

# Nominal NQ regular 23-hour trading session -> 1,380 observed minute rows.
# The actual data need not contain every scheduled minute. This is a fixed
# observation-count equivalent, not a calendar/session label.
DEFAULT_OBSERVATIONS_PER_DAY=1380
OBSERVATIONS_PER_BAR={"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DEFAULT_DATA)
    parser.add_argument("--output",default="results")
    parser.add_argument("--observations-per-market-day",type=int,default=DEFAULT_OBSERVATIONS_PER_DAY)
    parser.add_argument("--inverse",action="store_true",
                        help="Exploratory reversed signal; two-sided joint maxT.")
    args=parser.parse_args()
    file=Path(args.data).expanduser()
    cutoff=pd.Timestamp(DEFAULT_CUTOFF)
    minute=read_development(file,cutoff)
    print(f"Development only: {minute.index[0]} -> {minute.index[-1]}; exclusive holdout {cutoff}",flush=True)
    d=args.observations_per_market_day
    market,real=to_market_prices(minute,d)
    spec=(inverse_strategy if args.inverse else strategy)(d,OBSERVATIONS_PER_BAR)
    prefix="inverse_donchian_nq_market_days_" if args.inverse else "donchian_nq_market_days_"
    out=Path(args.output)/(prefix+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    alternative="two-sided" if args.inverse else "greater"
    print(f"Signal: {'inverse (exploratory)' if args.inverse else 'original'} | alternative: {alternative}",flush=True)
    print(f"One market day = {d:,} observed source rows; {len(market)/d:,.1f} market-day equivalents.",flush=True)
    sampler=partial(rank_market_sampling,observations_per_day=d,observations_per_bar=OBSERVATIONS_PER_BAR,
                    market_week_days=5,market_month_days=21)
    info,results,plateaus=run_fixed_grid_screen(
        market,spec,out,horizons=p.HORIZONS,calibration_fraction=p.CALIBRATION_FRACTION,
        adaptive_days=p.ADAPTIVE_DAYS,cusum_span=p.CUSUM_SPAN,cusum_threshold=p.CUSUM_THRESHOLD,
        n_boot=p.N_BOOT,random_state=p.RANDOM_STATE,alpha=p.ALPHA,
        min_plateau=p.MIN_PLATEAU,correlation_threshold=p.CORRELATION,
        sampler=sampler,real_clock=real,alternative=alternative)
    a=info["sampling"]["calibration_rows"]; b=info["sampling"]["complete_history_rows"]
    info.update(source=str(file),development_start=str(real[0]),development_end=str(real[-1]),
                exclusive_holdout_cutoff=DEFAULT_CUTOFF,development_rows=len(real),
                source_calibration_end=str(real[a-1]),source_evaluation_end=str(real[b-1]),
                observations_per_market_day=d,
                horizon_observation_counts={str(h):h*d for h in p.HORIZONS},
                lookbacks_market_days=[float(h)/24 for h in spec.sweeps[0].coordinates],
                sampling_week_market_days=5,sampling_month_market_days=21,
                target_policy="P[i+h*observations_per_market_day]/P[i]-1. Every eligible target is an observed Last row.",
                time_bar_policy="Sequential groups of native Last rows, no synthetic trades or prices.",
                notes=["Market day is a fixed observation-count equivalent, not the actual exchange session.",
                       "All statistical and strategy durations use the same observation clock.",
                       "Real UTC timestamps retained for event reports and exclusive holdout split.",
                       "Missing native observations also compress the observation clock; this is not data completeness verification.",
                       ("Exploratory data-driven inversion; same grid and observations; two-sided joint maxT, no holdout."
                        if args.inverse else "Same one-sided hypothesis, original grid and joint maxT; no inversion or holdout."),
                       "This update is development screening only; not a futures execution or walk-forward update."])
    if args.inverse:
        info.update(signal_direction="inverse", hypothesis_origin="exploratory_after_development_results",
                    independent_confirmation=False,
                    effect_definition="Mean future return after original bearish state minus mean after original bullish state.",
                    selection_rule="Positive inverse effects only; original positive effects cannot form inverse plateaus.",
                    prior_hypothesis="original Donchian direction on identical market-day grid")
    (out/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    plot_results(results,plateaus,out,day_label="market-day equivalents",
                 strategy_label="NQ inverse Donchian (exploratory)" if args.inverse else "NQ",
                 effect_label="Inverse bullish − inverse bearish" if args.inverse else "Bullish − bearish")
    print(f"Status: {info['status']} | family p: {info['family_p']} | significant: {info['significant']} | plateaus: {info['plateaus']} | representatives: {info['representatives']}",flush=True)
    if args.inverse:
        print(f"Significant in original direction: {info['significant_opposite']} | "
              f"Either direction: {info['significant_either_direction']}",flush=True)
    if info["reason"]: print(info["reason"],flush=True)
    print("Results:",out.resolve(),flush=True)

if __name__=="__main__":
    main()
