"""Development-only synchronized panels from partitioned minute Parquet files."""
from pathlib import Path
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
import pandas as pd

MINUTE_NS = 60_000_000_000
# Explicit cache-format revision (pre-memory-patch reader SHA256).
# Bump this if aggregation, screening, layout, or source interpretation changes.
CACHE_READER_REVISION = "15bf27f093b74cdeedc85fcbda818f72bca11f3328509200ab21958ecd03066c"

def _utc(v):
    return pd.to_datetime(v, utc=True)

def bar_minutes(frequency):
    step=pd.Timedelta(frequency)
    n,remainder=divmod(step.value,MINUTE_NS)
    if remainder or n<1 or 1440%n:
        raise ValueError("Panel frequency must be a positive whole-minute divisor of a UTC day.")
    return int(n)


@dataclass(frozen=True)
class UniverseScreen:
    """Causal prior-day liquidity ranking; daily membership independent of research bar size."""
    benchmark: str
    days: int
    size: int
    min_history_fraction: float
    frequency: str = "1h"

    def __post_init__(self):
        bar_minutes(self.frequency)
        if self.days<1 or self.size<1 or not 0<self.min_history_fraction<=1:
            raise ValueError("Invalid universe screen.")

    def rank(self,volume):
        volume=volume.drop(columns=[self.benchmark],errors="ignore")
        day=(volume.index-pd.Timedelta("1ns")).normalize()
        days=pd.date_range(volume.index[0].normalize(),volume.index[-1].normalize(),freq="D")
        daily=volume.groupby(day).sum(min_count=1).reindex(days)
        count=volume.groupby(day).count().reindex(days,fill_value=0)
        monthly=daily.rolling(self.days,min_periods=self.days).sum()
        complete=count.rolling(self.days,min_periods=self.days).sum()>=(1440//bar_minutes(self.frequency))*self.days*self.min_history_fraction
        monthly=monthly.where(complete & (monthly>0)).shift(1)
        monthly=monthly.reindex(sorted(monthly.columns),axis=1)
        return monthly.rank(axis=1,ascending=False,method="first")<=self.size

    def membership(self,data):
        """Use all-symbol screen results, when supplied, without reranking a pruned universe."""
        if "universe_eligible" in data.columns.get_level_values(0):
            daily=data.index.normalize()
            return data["universe_eligible"].loc[~daily.duplicated()].set_axis(daily[~daily.duplicated()]).reindex(
                pd.date_range(daily[0],daily[-1],freq="D"),fill_value=False)
        return self.rank(data["quote_volume"])


class MinuteParquetPanel:
    """Load complete UTC bars, never fill gaps or read holdout values.

    A configurable prior-day universe screen on a bounded coarser clock
    avoids allocating a dense fine-clock array for every historic listing.
    All daily ranks are computed over the full archive prefix; the fine
    panel retains the union of eligible symbols and the benchmark. Explicit
    causal membership is carried in the panel, not recomputed on the subset.
    Required columns: symbol, open_time, close, quote_volume.
    """
    def __init__(self, source, start, cache_dir=None, frequency="1h", screen=None):
        self.source=str(source)
        self.start=_utc(start)
        self.cache_dir=cache_dir
        self.frequency=frequency
        self.minutes=bar_minutes(frequency)
        self.screen=screen
        if screen is not None and bar_minutes(screen.frequency)%self.minutes:
            raise ValueError("Universe frequency must be a multiple of the native panel frequency.")

    def load(self, source, cutoff):
        import pyarrow as pa
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
        boundary=_utc(cutoff)
        step=pd.Timedelta(minutes=self.minutes)
        bar_ns=step.value
        if boundary<=self.start or self.start!=self.start.floor(step) or boundary!=boundary.floor(step):
            raise ValueError("Panel requires explicit native-bar-aligned start and exclusive cutoff.")
        root=Path(source).expanduser()
        files=sorted(root.rglob("*.parquet"))
        if not files: raise ValueError(f"No parquet files under {root}")
        fingerprint=dict(source=str(root.resolve()),start=str(self.start),cutoff=str(boundary),
                         frequency=self.frequency,screen=asdict(self.screen) if self.screen else None,
                         reader=CACHE_READER_REVISION,
                         files=[(str(p.relative_to(root)),p.stat().st_size,p.stat().st_mtime_ns) for p in files])
        key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
        cache=None
        if self.cache_dir is not None:
            cache=Path(self.cache_dir).expanduser()/f"panel_{self.minutes}min_development_{key}.parquet"
            if cache.exists():
                print(f"Using cached development panel: {cache}",flush=True)
                expected=pd.date_range(self.start+step,boundary,freq=step,inclusive="left",name="timestamp")
                from .resource_arrays import read_cached_panel
                return read_cached_panel(cache,expected)
        clock=pd.date_range(self.start+step,boundary,freq=step,inclusive="left")
        if not len(clock): raise ValueError("No complete development bars.")
        end_ns=clock[0].value
        n=len(clock)
        membership=None; retained=None
        if self.screen is not None:
            # At the final partial screen bar, no complete screen candle
            # beyond the exclusive fine cutoff may enter the rank.
            screen_step=pd.Timedelta(self.screen.frequency)
            screen_end=boundary.ceil(screen_step)
            coarse=MinuteParquetPanel(source,self.start,self.cache_dir,self.screen.frequency).load(source,screen_end)
            # If cutoff is off the screen grid, ceil excludes the next whole
            # candle; the last completed screen bar is strictly before cutoff.
            membership=self.screen.rank(coarse["quote_volume"])
            retained=sorted(set(membership.columns[membership.any(axis=0)])|{self.screen.benchmark})
            del coarse
            print(f"Prior-volume universe: {len(retained)} retained instruments (including hedge)",flush=True)
        state={}
        # Fine panel accumulators use relative minute offsets instead of epoch
        # nanoseconds. This is equivalent for overlap and completeness checks.
        import tempfile
        scratch=tempfile.TemporaryFile() if retained is not None else None
        def allocate(dtype,fill):
            if scratch is None: return np.full(n,fill,dtype=dtype)
            offset=scratch.seek(0,2); scratch.truncate(offset+n*np.dtype(dtype).itemsize)
            a=np.memmap(scratch,mode="r+",offset=offset,shape=(n,),dtype=dtype)
            a[:]=fill
            return a
        def accum(symbol, part):
            # One array per symbol/field; no materialized billion-row minute table.
            if symbol not in state:
                state[symbol]=(allocate(np.int16,0),allocate(np.float64,np.nan),allocate(np.float64,0),allocate(np.int16,-1),allocate(np.int16,-1))
            count,close,volume,lo,hi=state[symbol]
            pos=((part.index.to_numpy(np.int64)-end_ns)//bar_ns).astype(int)
            if (pos<0).any() or (pos>=n).any(): raise ValueError("Source bar crosses development boundary.")
            left=(part["lo"].to_numpy(np.int64)%bar_ns)//MINUTE_NS; right=(part["hi"].to_numpy(np.int64)%bar_ns)//MINUTE_NS
            overlap=(count[pos]>0)&(left<=hi[pos])&(right>=lo[pos])
            if overlap.any(): raise ValueError(f"Overlapping source minute partitions for {symbol}")
            newer=(count[pos]==0)|(right>hi[pos])
            close[pos[newer]]=part.close.to_numpy(float)[newer]
            volume[pos]+=part.volume.to_numpy(float)
            lo[pos]=np.where(count[pos]==0,left,np.minimum(lo[pos],left))
            hi[pos]=np.maximum(hi[pos],right)
            count[pos]+=part["count"].to_numpy(np.int16)
            if (count[pos]>self.minutes).any(): raise ValueError(f"Duplicate minute count for {symbol}")
        for i,path in enumerate(files,1):
            schema=pq.read_schema(path)
            typ=schema.field("open_time").type
            if not pa.types.is_timestamp(typ):
                raise ValueError(f"Expected timestamp open_time, got {typ} in {path}")
            def scalar(t):
                if typ.tz is None: t=t.tz_localize(None)
                else: t=t.tz_convert(typ.tz)
                return pa.scalar(t.to_pydatetime(),type=typ)
            # A bar ending at the cutoff itself is excluded, even if its open is before it.
            filt=(ds.field("open_time")>=scalar(self.start)) & (ds.field("open_time")<scalar(boundary-step))
            dataset=ds.dataset(str(path),format="parquet")
            if retained is not None: filt=filt & ds.field("symbol").isin(retained)
            for batch in dataset.scanner(columns=["symbol","open_time","close","quote_volume"],filter=filt,batch_size=250_000).to_batches():
                q=batch.to_pandas()
                if q.empty: continue
                q["minute"]=_utc(q.open_time).astype("datetime64[ns, UTC]").astype("int64")
                if q.symbol.isna().any() or (q.minute%MINUTE_NS!=0).any():
                    raise ValueError(f"Invalid source minute or symbol in {path}")
                if not np.isfinite(q[["close","quote_volume"]].to_numpy(float)).all() or (q.close<=0).any() or (q.quote_volume<0).any():
                    raise ValueError(f"Invalid source close or volume in {path}")
                q=q.sort_values(["symbol","minute"])
                if q.duplicated(["symbol","minute"]).any(): raise ValueError(f"Duplicate minute in {path}")
                q["bar"]=(q.minute//bar_ns+1)*bar_ns
                g=q.groupby(["symbol","bar"],sort=False,observed=True).agg(
                    count=("minute","size"),lo=("minute","min"),hi=("minute","max"),
                    close=("close","last"),volume=("quote_volume","sum"))
                for symbol,part in g.groupby(level=0,sort=False,observed=True):
                    accum(str(symbol),part.droplevel(0))
            if i%25==0 or i==len(files): print(f"{self.frequency} development panel: {i}/{len(files)} files, {len(state)} symbols",flush=True)
        closes={}; volumes={}
        for symbol,(count,close,volume,lo,hi) in sorted(state.items()):
            ok=(count==self.minutes)&(hi-lo==self.minutes-1)
            if ok.any():
                close[~ok]=np.nan;volume[~ok]=np.nan
                closes[symbol]=close;volumes[symbol]=volume
        if not closes: raise ValueError("No complete native-bar data.")
        if self.screen and not set(retained)<=set(closes):
            raise ValueError("A ranked instrument has no complete native data.")
        frames={"close":pd.DataFrame(closes,index=clock,copy=False),
                "quote_volume":pd.DataFrame(volumes,index=clock,copy=False)}
        if membership is not None:
            # Repeat each day's already-known rank. The source prefix hash
            # includes these flags and every sliced phase sees only its rows.
            frames["universe_eligible"]=membership.reindex(index=clock.normalize(),
                columns=[s for s in closes if s!=self.screen.benchmark],fill_value=False).fillna(False).set_axis(clock)
        data=pd.concat(frames,axis=1,copy=False)
        if scratch is not None: scratch.close()
        data.index.name="timestamp"
        if cache is not None:
            cache.parent.mkdir(parents=True,exist_ok=True)
            import tempfile
            with tempfile.NamedTemporaryFile(dir=cache.parent,suffix=".parquet",delete=False) as f:
                temp=Path(f.name)
            try:
                data.to_parquet(temp)
                temp.replace(cache)
            finally: temp.unlink(missing_ok=True)
        return data

@dataclass(frozen=True)
class ContractDelisting:
    """One historical exchange announcement and its effective settlement time."""
    symbol: str
    announced: str
    settlement: str
    source: str

    def __post_init__(self):
        if not self.symbol or not self.source or _utc(self.announced)>=_utc(self.settlement):
            raise ValueError("Invalid contract delisting.")

    @property
    def notice(self):
        return _utc(self.announced)

    @property
    def deadline(self):
        return _utc(self.settlement)


def tradeable_prices(data, delistings=(), directory=None):
    """Keep the original cached screen; never treat zero-trade bars as fills.

    The cleaned price block is also the research price panel. No substitution
    or forward fill. The source cache remains intact.
    """
    from .resource_arrays import work_array
    if len({d.symbol for d in delistings})!=len(delistings):
        raise ValueError("Duplicate contract delisting.")
    close=data["close"]
    volume=data["quote_volume"]
    deadlines={d.symbol:d.deadline for d in delistings}
    buf=work_array(close.shape,np.float64,order="F",directory=directory)
    for j,s in enumerate(close.columns):
        px=close[s].to_numpy(dtype=float,copy=False)
        vol=volume[s].to_numpy(dtype=float,copy=False)
        valid=np.isfinite(px)&(px>0)&np.isfinite(vol)&(vol>0)
        if s in deadlines: valid &= data.index<deadlines[s]
        buf[:,j]=np.where(valid,px,np.nan)
    if isinstance(buf,np.memmap): buf.flush()
    with pd.option_context("mode.copy_on_write",True):
        frames=[pd.DataFrame(buf,index=data.index,columns=data["close"].columns,copy=False)]
        fields=["close"]
        for field in data.columns.get_level_values(0).unique():
            if field!="close":
                fields.append(field); frames.append(data[field])
        out=pd.concat(frames,keys=fields,axis=1,copy=False)
        out=out.reindex(columns=data.columns,copy=False)
        for j,s in enumerate(close.columns):
            if not np.shares_memory(out["close",s].to_numpy(copy=False),buf[:,j]):
                raise RuntimeError("Pandas copied the mapped research price block.")
        for col in data.columns:
            if col[0]!="close" and not np.shares_memory(out[col].to_numpy(copy=False),data[col].to_numpy(copy=False)):
                raise RuntimeError("Pandas copied the unmodified panel field.")
    return out


class TradeableMinuteParquetPanel(MinuteParquetPanel):
    """A research-price view of the existing raw cache, not a new cache."""
    def __init__(self,*args,delistings=(),**kwargs):
        super().__init__(*args,**kwargs)
        self.delistings=tuple(delistings)

    def load(self,source,cutoff):
        raw=super().load(source,cutoff)
        print("Applying positive-volume and announced-contract price availability rules to cached panel",flush=True)
        return tradeable_prices(raw,self.delistings,
            directory=Path(self.cache_dir).expanduser() if self.cache_dir else None)
