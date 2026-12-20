"""Trade-only OHLC with explicit, quote-assisted minute coverage.

Positive simultaneous minute-close quote pairs are evidence of feed activity,
not proof of a complete trade feed or synchronized executable quotes.
No synthetic price observations or volume are created.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OHLC=("open","high","low","close")
ONE_MINUTE=pd.Timedelta(minutes=1)


def read_quote_close(root, kind, contract):
    """Read the exact raw NinjaTrader schema used by build_nasdaq_series.py."""
    import pyarrow.parquet as pq
    files=sorted((Path(root)/"minute"/kind/contract).glob("*.parquet"))
    if not files:
        return pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
    raw=pq.read_table([str(p) for p in files],columns=["utc_us","close"]).to_pandas()
    t=raw["utc_us"]
    if pd.api.types.is_integer_dtype(t.dtype):
        index=pd.DatetimeIndex(pd.to_datetime(t,unit="us",utc=True)).as_unit("ns")
    elif pd.api.types.is_datetime64_any_dtype(t.dtype):
        index=pd.DatetimeIndex(pd.to_datetime(t,utc=True)).as_unit("ns")
    else:
        raise ValueError(f"{contract}/{kind}: unknown timestamp format")
    if index.hasnans or index.has_duplicates or not index.equals(index.floor("min")):
        raise ValueError(f"{contract}/{kind}: invalid timestamps")
    return pd.Series(pd.to_numeric(raw.close,errors="raise").to_numpy(float),
                     index=index).sort_index()


def active_quote_minutes(root, series_directory, first, last, *, reader=read_quote_close):
    """Use the FROZEN active contract ledger, not the most liquid quote source.

    Outgoing contract supplies roll anchor; incoming supplies subsequent minutes.
    Restrict returned evidence to the supplied training prefix.
    """
    series_directory=Path(series_directory)
    meta=json.loads((series_directory/"summary.json").read_text())
    rolls=pd.read_csv(series_directory/"rolls.csv")
    if len(rolls)!=int(meta["roll_count"]):
        raise ValueError("Roll ledger and summary disagree")
    first=pd.to_datetime(first,utc=True); last=pd.to_datetime(last,utc=True)
    if first>last or first<pd.to_datetime(meta["start"],utc=True) or last>pd.to_datetime(meta["end"],utc=True):
        raise ValueError("Requested range is outside the continuous series")
    names=[meta["first_contract"]]
    boundaries=[]
    for row in rolls.itertuples(index=False):
        if row.old_contract!=names[-1]:
            raise ValueError("Discontinuous roll ledger")
        anchor=pd.to_datetime(row.roll_timestamp,utc=True)
        if boundaries and anchor<=boundaries[-1]:
            raise ValueError("Nonchronological roll ledger")
        if anchor!=anchor.floor("min"):
            raise ValueError("Roll anchor is not on minute grid")
        boundaries.append(anchor); names.append(row.new_contract)
    if names[-1]!=meta["last_contract"]:
        raise ValueError("Final contract does not match summary")
    chunks=[]
    for i,name in enumerate(names):
        lower=first if i==0 else max(first,boundaries[i-1]+ONE_MINUTE)
        upper=last if i==len(boundaries) else min(last,boundaries[i])
        if lower>upper:
            continue
        b=reader(root,"Bid",name).loc[lower:upper]
        a=reader(root,"Ask",name).loc[lower:upper]
        both=pd.concat([b.rename("bid"),a.rename("ask")],axis=1,join="inner")
        ok=(np.isfinite(both.bid)&np.isfinite(both.ask)&(both.bid>0)&(both.ask>both.bid))
        chunks.append(both.index[ok])
        print(f"  {name}: {int(ok.sum()):,} positive quote pairs",flush=True)
    result=pd.DatetimeIndex([],tz="UTC")
    if chunks:
        result=chunks[0].append(chunks[1:]).sort_values()
    if result.has_duplicates:
        raise ValueError("Active quote segments overlap")
    return result.as_unit("ns")


def quote_covered_time_bars(minute, frequency, *, quotes):
    """Require evidence in every source minute, and >=1 real Last bar.

    Each aggregated price is calculated ONLY from real observed Last prices.
    Quote-only minutes are accepted as coverage evidence, not as prices.
    Entirely quote-only intervals are unavailable. No forward filling.
    """
    n=int(pd.Timedelta(frequency)/ONE_MINUTE)
    if n<1 or pd.Timedelta(frequency)!=n*ONE_MINUTE:
        raise ValueError("Expected a positive whole-minute duration")
    if not len(minute) or minute.index.tz is None or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Expected unique chronological observed Last bars")
    if not minute.index.equals(minute.index.floor("min")):
        raise ValueError("Off-grid Last bar")
    quotes=pd.DatetimeIndex(quotes)
    if quotes.tz is None or quotes.hasnans or quotes.has_duplicates or not quotes.equals(quotes.floor("min")):
        raise ValueError("Expected unique on-grid quote evidence")
    covered=minute.index.union(quotes[(quotes>=minute.index[0])&(quotes<=minute.index[-1])])
    columns={k:v for k,v in zip(OHLC,("first","max","min","last")) if k in minute}
    if "close" not in columns:
        raise ValueError("Last close required")
    groups=minute.resample(f"{n}min",closed="right",label="right")
    bars=groups.agg(columns)
    count=groups[list(columns)].count()
    complete_rows=count.eq(count["close"],axis=0).all(axis=1)
    trade_count=count["close"]
    support=pd.Series(1,index=covered,dtype=np.int8).resample(
        f"{n}min",closed="right",label="right").size().reindex(bars.index,fill_value=0)
    ok=(support==n)&(trade_count>0)&complete_rows
    bars.loc[~ok,:]=np.nan
    return bars.loc[bars.index<=minute.index[-1]]


def coverage_by_year(minute, quotes):
    """Counts over the training prefix; no assumption about closed hours."""
    rows=pd.DataFrame({"last_minutes":1},index=minute.index).groupby(minute.index.year).sum()
    only=quotes.difference(minute.index)
    count=pd.Series(1,index=only,dtype=int).groupby(only.year).sum()
    rows["quote_only_minutes"]=count.reindex(rows.index,fill_value=0)
    return rows
