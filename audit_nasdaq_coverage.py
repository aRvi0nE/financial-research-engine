"""Audit quote-supported NQ data, development only."""
from functools import partial
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import pandas as pd
import numpy as np

from research.futures_candles import (
    active_quote_minutes, quote_covered_time_bars, coverage_by_year,
)
from research.general.signal_study import forward_returns, complete_time_bars
from research.general.pipeline import load_development
from strategies.intraday_trend_nasdaq import (
    study_spec, observe, cash_schedule, NY,
)
DEFAULT_DATA = "~/nasdaq_continuous/NQ/NQ_1m.csv"
DEFAULT_CUTOFF = "2023-07-28T06:50:24Z"


def annual_eligibility(minute,spec,schedule,builder):
    # The longest speed and noise history determine the common eligibility
    # clock; ER threshold does not enter eligibility.
    config={"max_history":{k:max(v) for k,v in spec.axes.items()}}
    rows=[]
    for r in spec.representations:
        old=observe(minute,r,config,schedule=schedule,bar_builder=complete_time_bars)
        new=observe(minute,r,config,schedule=schedule,bar_builder=builder)
        if not old.signals.index.isin(new.signals.index).all():
            raise ValueError(f"{r}: corrected clock unexpectedly lost strict observations")
        for label,p in [("strict",old),("quote_supported",new)]:
            y=forward_returns(minute.close,p.signals.index,spec.return_windows,p.target_deadline)
            for h in y:
                valid=y[h].dropna()
                for year,count in valid.groupby(valid.index.tz_convert(NY).year).size().items():
                    rows.append(dict(year=year,representation=r,future_window=h,
                                     policy=label,eligible=int(count)))
        print(f"  {r}: {len(old.signals):,} strict -> {len(new.signals):,} quote-supported observations",flush=True)
    result=pd.DataFrame(rows).pivot_table(index=["year","representation","future_window"],
        columns="policy",values="eligible",fill_value=0,aggfunc="sum").reset_index()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DEFAULT_DATA)
    parser.add_argument("--cutoff",default=DEFAULT_CUTOFF)
    parser.add_argument("--raw",default="~/nasdaq_raw")
    parser.add_argument("--output-dir",default="results")
    args=parser.parse_args()
    file=Path(args.data).expanduser()
    minute,cutoff=load_development(file,cutoff=args.cutoff)
    minute=minute[["open","high","low","close"]].astype(float)
    if not minute.index.equals(minute.index.floor("min")) or not np.isfinite(minute.to_numpy()).all() or (minute<=0).any().any():
        raise ValueError("Invalid completed minute OHLC")
    if ((minute.high<minute[["open","close"]].max(axis=1))|
        (minute.low>minute[["open","close"]].min(axis=1))).any():
        raise ValueError("Invalid source OHLC")
    print(f"Development only: {minute.index[0]} -> {minute.index[-1]}; holdout {cutoff}",flush=True)
    quotes=active_quote_minutes(Path(args.raw).expanduser(),file.parent,minute.index[0],minute.index[-1])
    builder=partial(quote_covered_time_bars,quotes=quotes)
    schedule=cash_schedule(minute.index)
    spec=study_spec()
    out=Path(args.output_dir)/("nq_quote_coverage_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    coverage=coverage_by_year(minute,quotes)
    coverage.to_csv(out/"quote_coverage_by_year.csv",index_label="year")
    print("\nObserved Last and quote-only minutes (UTC years):\n"+coverage.to_string(),flush=True)
    annual=annual_eligibility(minute,spec,schedule,builder)
    annual.to_csv(out/"eligible_by_year.csv",index=False)
    focused=annual[(annual.representation=="15min")&(annual.future_window=="2h")]
    print("\n15-minute candles, two-hour target (NY years):\n"+
          focused[["year","strict","quote_supported"]].to_string(index=False),flush=True)
    meta=dict(policy="positive active-contract bid/ask minute pair or observed Last; "
                     "at least one actual Last bar per candle; no synthetic prices or volume",
              limitation="Quote activity does not prove trade-feed completeness.",
              start=str(minute.index[0]),end=str(minute.index[-1]),exclusive_holdout_cutoff=str(cutoff),
              raw=str(Path(args.raw).expanduser()),source=str(file),holdout_analysed=False)
    (out/"summary.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Coverage audit:",out.resolve(),flush=True)
if __name__=="__main__":
    main()
