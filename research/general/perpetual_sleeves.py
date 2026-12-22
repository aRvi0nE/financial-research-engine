"""Dimensionless, independent continuous perpetual-pair execution.

No OHLC touch fills or exchange liquidation guarantees. Signals at a
completed representation bar may trade on the following native-bar close only.
Funding is charged to quantities held before orders at the aligned bar.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from .pipeline import ExecutionBlocked
from .selection_pipeline import write_json


@dataclass(frozen=True)
class PerpetualSettings:
    funding_root: str
    fee_bps: float=5.
    slippage_bps: float=5.
    maintenance_fraction: float=.10
    funding_timestamp_unit: str|None=None
    allow_missing_funding_price_proxy: bool=False

    def __post_init__(self):
        if not (np.isfinite([self.fee_bps,self.slippage_bps,self.maintenance_fraction]).all()
                and min(self.fee_bps,self.slippage_bps)>=0 and 0<self.maintenance_fraction<1):
            raise ValueError("Invalid provisional execution assumptions.")

    @property
    def cost(self): return (self.fee_bps+self.slippage_bps)/10000.


def read_funding(root, first, last, unit=None):
    """Read only events in the supplied phase prefix (not holdout values)."""
    try:
        import pyarrow as pa
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ExecutionBlocked("Funding reader requires pyarrow.") from exc
    files=sorted(Path(root).expanduser().rglob("*.parquet"))
    if not files: raise ExecutionBlocked(f"No historical funding files under {root}")
    cols=["symbol","funding_time","interval_hours","rate"]
    frames=[]
    for path in files:
        schema=pq.read_schema(path)
        if not set(cols)<=set(schema.names):
            raise ExecutionBlocked(f"Funding schema mismatch in {path.name}: {schema.names}")
        typ=schema.field("funding_time").type
        if pa.types.is_timestamp(typ):
            def scalar(t):
                return pa.scalar((t.tz_localize(None) if typ.tz is None else t.tz_convert(typ.tz)).to_pydatetime(),type=typ)
        elif pa.types.is_integer(typ) and unit in ("s","ms","us","ns"):
            divisor={"s":10**9,"ms":10**6,"us":10**3,"ns":1}[unit]
            def scalar(t): return pa.scalar(t.value//divisor,type=typ)
        else:
            raise ExecutionBlocked(f"Unsupported funding_time type {typ}; specify timestamp unit for numeric values.")
        filt=(ds.field("funding_time")>=scalar(first))&(ds.field("funding_time")<=scalar(last))
        frame=ds.dataset(str(path),format="parquet").to_table(columns=cols,filter=filt).to_pandas()
        if len(frame):
            frame["funding_time"]=pd.to_datetime(frame.funding_time,utc=True,
                unit=unit if pa.types.is_integer(typ) else None)
            frames.append(frame)
    if not frames: raise ExecutionBlocked("No historical funding observations in phase.")
    q=pd.concat(frames,ignore_index=True)
    if q.symbol.isna().any() or q.funding_time.isna().any() or q.duplicated(["symbol","funding_time"]).any():
        raise ExecutionBlocked("Invalid or duplicate funding events.")
    q["rate"]=pd.to_numeric(q.rate,errors="raise")
    q["interval_hours"]=pd.to_numeric(q.interval_hours,errors="raise")
    if not np.isfinite(q[["rate","interval_hours"]]).all().all() or (q.interval_hours<=0).any():
        raise ExecutionBlocked("Invalid funding rates or intervals.")
    return q


def funding_arrays(q,index,symbols,frequency="1h"):
    """Rate, observation flag, and freshness by symbol and native bar.

    Exact event timestamps are rounded UP, not down; a subhour settlement
    uses the next native-bar close proxy and is charged before that bar's trades.
    For coverage only, nominal event hours are rounded to the closest hour
    (up to five minutes of exchange timestamp jitter). Missing expected
    settlement slots block the ledger rather than being interpreted as zero.
    """
    from .panel_data import bar_minutes
    bar_minutes(frequency)
    index=index.as_unit("ns")
    from .resource_arrays import work_array,row_major
    shape=(len(index),len(symbols))
    rate=work_array(shape,float,fill=0.,order="F")
    seen=work_array(shape,bool,fill=False,order="F")
    fresh=work_array(shape,bool,fill=False,order="F")
    groups={str(s):v for s,v in q.groupby("symbol",sort=False,observed=True)}
    for j,s in enumerate(symbols):
        if s not in groups: continue
        v=groups[s].sort_values("funding_time")
        if not len(v): continue
        actual=pd.DatetimeIndex(v.funding_time).as_unit("ns")
        times=actual.ceil(frequency)
        nominal=actual.round("h")
        if (np.abs(actual-nominal)>pd.Timedelta(minutes=5)).any():
            raise ExecutionBlocked(f"Non-hourly funding schedule for {s}; cannot align the declared nominal-hour funding schedule.")
        if times.has_duplicates or nominal.has_duplicates:
            raise ExecutionBlocked(f"Multiple funding events in one nominal hour for {s}.")
        loc=index.get_indexer(times)
        m=loc>=0
        rate[loc[m],j]=v.rate.to_numpy(float)[m];seen[loc[m],j]=True
        previous=nominal.searchsorted(index,side="right")-1
        exists=previous>=0
        age=(index.asi8[exists]-nominal.asi8[previous[exists]])/3.6e12
        declared=v.interval_hours.to_numpy(float)
        # For an observed interval change, accept the new declared cadence
        # only if the next actual event confirms it. Coverage validation does
        # not generate trade signals or set exposure.
        steps=np.diff(nominal.asi8)/3.6e12
        allowed=declared.copy()
        changed=(steps>declared[:-1])&(steps<=declared[1:])
        allowed[:-1]=np.where(changed,declared[1:],declared[:-1])
        fresh[exists,j]=age<allowed[previous[exists]]
        # Include the arrival hour after a missing event in the invalid gap.
        gaps=steps>allowed[:-1]
        for k in np.flatnonzero(gaps):
            a=nominal[k]+pd.Timedelta(hours=float(allowed[k]))
            fresh[(index>=a)&(index<=times[k+1]),j]=False
    return row_major(rate),row_major(seen),row_major(fresh)


def first_funding_indices(q,index,symbols):
    """Earliest bar on which an actual funding observation is known."""
    first=q.groupby("symbol",observed=True).funding_time.min()
    return np.array([index.searchsorted(first[s],side="left") if s in first else len(index)
                     for s in symbols],dtype=int)


def replay_pairs(prices,event,active,beta,rate,seen,fresh,side,slots,cost,maintenance,*,close_before_boundary=False,frequency="1h",
                 first_funding=None,delisting_indices=None,symbols=None,index=None,zero_volume=None,
                 allow_missing_funding_price_proxy=False):
    """Return end-bar equity with unit initial capital and ledger totals.

    prices[:,0] is BTC; the remaining columns are separate alt/BTC pairs.
    All intent arrays already refer to the prior completed bar.
    """
    p=np.asarray(prices,float);n,m=p.shape; m-=1
    if n<1 or side not in (-1,1) or slots<1 or any(np.shape(x)!=(n,m) for x in (event,active,beta)):
        raise ValueError("Invalid pair execution inputs.")
    first_funding=np.zeros(m+1,dtype=int) if first_funding is None else np.asarray(first_funding,dtype=int)
    delisting_indices=np.full(m,n,dtype=int) if delisting_indices is None else np.asarray(delisting_indices,dtype=int)
    if zero_volume is not None and np.shape(zero_volume)!=p.shape:
        raise ValueError("Invalid observed zero-volume flags.")
    if first_funding.shape!=(m+1,) or delisting_indices.shape!=(m,):
        raise ValueError("Invalid contract/funding availability indices.")
    def context(i,legs=None):
        bar=str(index[i]) if index is not None else str(i)
        names=", ".join(str(symbols[j]) for j in legs) if symbols is not None and legs is not None else ""
        return f"{bar} ({names})" if names else bar
    # For chronological phase cuts at midnight, be flat at the last
    # completed bar strictly BEFORE the boundary: funding timestamps can
    # be milliseconds after that boundary and are not in the past prefix.
    last_trade=n-2 if close_before_boundary and n>=2 else n-1
    qa=np.zeros(m);qb=np.zeros(m);pending=np.zeros(m,bool)
    last=np.full(m+1,np.nan)
    last_mark_bar=np.full(m+1,-1,dtype=np.int64)
    missing_funding_candle_counts=np.zeros(m+1,dtype=np.int64)
    max_stale_funding_bars=0; stale_funding_abs_amount=0.
    equity=1.;curve=np.empty(n)
    entries=exits=missed=stale=unavailable_funding=stale_funding_marks=0; trading_cost=funding=gross_pnl=0.;peak_gross=0.;liquidated=False
    for i in range(n):
        px=p[i];ok=np.isfinite(px)&(px>0)
        held=qa!=0
        if np.any(held&(i>=delisting_indices)):
            legs=np.flatnonzero(held&(i>=delisting_indices))+1
            raise ExecutionBlocked(f"Open pair reached contract settlement without an executable exit at {context(i,legs)}.")
        stale+=int(np.sum(held&(~ok[1:]|~ok[0])))
        mark=np.where(ok,px,last)
        delta=np.where(ok&np.isfinite(last),px-last,0.)
        pnl=float(qa@delta[1:]+qb.sum()*delta[0]); equity+=pnl; gross_pnl+=pnl
        last=mark
        last_mark_bar[ok]=i
        if held.any():
            if not fresh[i,0] or not fresh[i,1:][held].all():
                missing=np.r_[True,held] & ~fresh[i]
                raise ExecutionBlocked(f"Missing funding coverage on held legs at {context(i,np.flatnonzero(missing))}.")
            if (seen[i,0] and not ok[0]) or np.any(held&seen[i,1:]&~ok[1:]):
                missing_marks=np.r_[True,held] & seen[i] & ~ok
                # Funding is a payment on an existing position, not a fill.
                # Apply the recorded rate to the same causal last mark that
                # values the held position. Missing bars never create quotes.
                observed_zero=np.zeros(m+1,bool) if zero_volume is None else zero_volume[i]
                permitted=(observed_zero | allow_missing_funding_price_proxy)&np.isfinite(mark)&(mark>0)&(last_mark_bar>=0)
                bad=missing_marks & ~permitted
                if bad.any():
                    raise ExecutionBlocked(f"Missing price at funding settlement at {context(i,np.flatnonzero(bad))}.")
                stale_funding_marks+=int(missing_marks.sum())
                missing_funding_candle_counts+=missing_marks&~observed_zero
                max_stale_funding_bars=max(max_stale_funding_bars,int((i-last_mark_bar[missing_marks]).max()))
                # Absolute gross approximate payments, before pair netting.
                # This is the size of the proxy-valued payment, not its error.
                stale_alt=missing_marks[1:]
                stale_funding_abs_amount+=float(np.sum(np.abs(qa[stale_alt]*mark[1:][stale_alt]*rate[i,1:][stale_alt])))
                if missing_marks[0]:
                    stale_funding_abs_amount+=float(np.abs(qb[held]).sum()*mark[0]*abs(rate[i,0]))
            paid=float(np.dot(qa[held]*mark[1:][held],rate[i,1:][held])+
                       qb[held].sum()*mark[0]*rate[i,0])
            equity-=paid;funding+=paid
        gross=float(np.dot(np.abs(qa[held]),mark[1:][held])+np.abs(qb[held]).sum()*(mark[0] if held.any() else 0.))
        if gross>0:
            peak_gross=max(peak_gross,gross/max(equity,1e-12))
        if held.any() and equity<=maintenance*gross:
            liquidated=True
        pending |= held & (~active[i]|event[i])
        if i>=last_trade or liquidated: pending |= held
        close=held&pending&ok[1:]&ok[0]
        if close.any():
            amount=float(np.dot(np.abs(qa[close]),px[1:][close])+np.abs(qb[close]).sum()*px[0])
            equity-=amount*cost;trading_cost+=amount*cost
            exits+=int(close.sum());qa[close]=0;qb[close]=0;pending[close]=False
        if (i>=last_trade or liquidated) and np.any(qa!=0):
            raise ExecutionBlocked("Cannot liquidate all open pairs at phase/margin boundary.")
        if liquidated or equity<=0:
            liquidated=True; equity=max(0.,equity)
        if i<last_trade and not liquidated:
            for j in np.flatnonzero(event[i]&active[i]&(qa==0)&(i<delisting_indices)):
                b=beta[i,j]
                if not (ok[0] and ok[j+1] and np.isfinite(b) and b>0):
                    missed+=1; continue
                if i<first_funding[0] or i<first_funding[j+1]:
                    # The history has not begun. Do not invent a rate, delay
                    # the entry, or use knowledge of a future observation.
                    unavailable_funding+=1;missed+=1;continue
                if not (fresh[i,0] and fresh[i,j+1]):
                    raise ExecutionBlocked(f"Missing funding history at prospective entry {context(i,[0,j+1])}.")
                h=qa!=0
                current=float(np.dot(np.abs(qa[h]),mark[1:][h])+np.abs(qb[h]).sum()*(mark[0] if h.any() else 0.))
                # Equally sized slots, limited by available gross collateral;
                # no rebalance of an existing pair and no free BTC netting.
                gross_entry=min(equity/slots,max(0.,(equity-current)/(1+cost)))
                if gross_entry<=0: missed+=1;continue
                qa[j]=side*gross_entry/(1+b)/px[j+1]
                qb[j]=-side*gross_entry*b/(1+b)/px[0]
                equity-=gross_entry*cost;trading_cost+=gross_entry*cost;entries+=1
        curve[i]=max(0.,equity)
    return curve,dict(entries=entries,exits=exits,missed_entries=missed,entries_skipped_before_funding_history=unavailable_funding,stale_mark_pair_hours=stale*(pd.Timedelta(frequency)/pd.Timedelta("1h")),
                      gross_price_pnl=gross_pnl,trading_cost=trading_cost,funding_paid=funding,funding_stale_mark_events=stale_funding_marks,
                      funding_missing_candle_mark_events=int(missing_funding_candle_counts.sum()),
                      funding_missing_candle_marks_by_symbol={str(symbols[j] if symbols is not None else j):int(v) for j,v in enumerate(missing_funding_candle_counts) if v},
                      funding_stale_mark_max_minutes=float(max_stale_funding_bars*(pd.Timedelta(frequency)/pd.Timedelta("1min"))),
                      funding_stale_mark_abs_amount=stale_funding_abs_amount,
                      max_observed_gross_to_equity=peak_gross,modeled_liquidation=liquidated,
                      ending_equity=float(curve[-1]))


def phase_returns(curve,index,start,end):
    daily=pd.Series(curve,index=index).reindex(pd.date_range(start+pd.Timedelta(days=1),end,freq="D"))
    if daily.isna().any(): raise ExecutionBlocked("Incomplete daily equity grid.")
    previous=np.r_[1.,daily.to_numpy()[:-1]]
    return pd.Series(np.divide(daily,previous,out=np.ones(len(daily)),where=previous>0)-1,index=daily.index)
