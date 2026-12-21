"""Explicit same-instrument futures execution on the raw active-contract ledger.

The continuous series is used for forecasts, never for contract mark-to-market.
A fixed integer-contract sizing policy and declared per-side costs are required.
Minute-close spread is a proxy, not a synchronized executable bid/ask.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .weighting import _grid, _target, WINDOW_DAYS
from .weight_validation import pbo_from_stats, PBO_BLOCKS, TIE_TOL
from .selection_pipeline import write_json
from .pipeline import _equity_frame

@dataclass(frozen=True)
class FuturesSettings:
    symbol: str
    capital_usd: float
    max_contracts: int
    multiplier_usd: float
    tick_size: float
    commission_per_side_usd: float
    extra_slippage_ticks: float
    missing_spread_ticks: float | None
    initial_margin_usd: float
    maintenance_margin_usd: float
    position: str

    def __post_init__(self):
        if not self.symbol or self.position not in ("long_cash","long_short"):
            raise ValueError("Declare instrument and position policy.")
        pos=(self.capital_usd,self.multiplier_usd,self.tick_size,self.initial_margin_usd,self.maintenance_margin_usd)
        if any(not math.isfinite(x) or x<=0 for x in pos) or self.initial_margin_usd<self.maintenance_margin_usd:
            raise ValueError("Specify valid multiplier, tick, capital and margins.")
        if type(self.max_contracts) is not int or self.max_contracts<1:
            raise ValueError("Specify positive integer maximum contracts.")
        costs=(self.commission_per_side_usd,self.extra_slippage_ticks)
        if self.missing_spread_ticks is not None: costs+= (self.missing_spread_ticks,)
        if any(not math.isfinite(x) or x<0 for x in costs):
            raise ValueError("Specify nonnegative costs.")

class FuturesPortfolio:
    def __init__(self,ledger_path,roll_path,settings:FuturesSettings):
        self.ledger_path=Path(ledger_path).expanduser()
        self.roll_path=Path(roll_path).expanduser()
        self.settings=settings
        self.raw=None

    def manifest(self):
        return dict(model="raw_same_instrument_futures_close_proxy",ledger=str(self.ledger_path),
                    rolls=str(self.roll_path),settings=asdict(self.settings),
                    convention="Mark raw contracts; costs = commission + half positive observed minute spread + extra ticks. Roll both legs at simultaneous last-close proxies. Constant declared margin; no intrabar liquidation modeled.")

    def _spread(self,spread,status):
        s=self.settings
        x=np.asarray(spread,float); ok=(np.asarray(status)=="positive")&np.isfinite(x)&(x>0)
        if not ok.all() and s.missing_spread_ticks is None:
            # Unknown cost is not zero. Execution refuses to proceed before assigning a policy.
            raise ValueError("Missing or nonpositive quote spreads: explicitly specify missing_spread_ticks.")
        return np.where(ok,x,0. if s.missing_spread_ticks is None else s.missing_spread_ticks*s.tick_size)

    def bind(self,data,real,cutoff):
        # Only the existing same-symbol native ledger can provide actual fills.
        raw=pd.read_parquet(self.ledger_path)
        raw["timestamp"]=pd.to_datetime(raw.timestamp,utc=True)
        raw=raw.loc[raw.timestamp<cutoff].set_index("timestamp")
        raw.index=raw.index.as_unit("ns")
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Invalid raw execution chronology.")
        if not raw.index.equals(real):
            raise ValueError("Raw ledger must align exactly to the same instrument and native observations; NQ-to-MNQ cross-instrument mapping is not implicit.")
        s=self.settings
        if not raw.contract.astype(str).str.startswith(s.symbol+"_").all():
            raise ValueError("Execution symbol does not match ledger.")
        if not np.allclose(raw.price_multiplier_usd,s.multiplier_usd):
            raise ValueError("Contract multiplier mismatch.")
        if not np.allclose(raw.close*raw.adjustment_factor,data.close,rtol=1e-8,atol=1e-6):
            raise ValueError("Adjusted research vs raw ledger mismatch.")
        spread=self._spread(raw.spread_points_proxy,raw.quote_status)
        cost=s.commission_per_side_usd+s.multiplier_usd*(spread/2+s.extra_slippage_ticks*s.tick_size)
        self.raw=pd.DataFrame(dict(price=raw.close,contract=raw.contract,cost=cost,
                            roll=raw.roll_at_close.astype(bool),next_price=np.nan,next_cost=np.nan),index=real)
        rolls=pd.read_csv(self.roll_path)
        if len(rolls):
            rolls["roll_timestamp"]=pd.to_datetime(rolls.roll_timestamp,utc=True)
            rolls=rolls.loc[rolls.roll_timestamp<cutoff].set_index("roll_timestamp")
        else: rolls=rolls.set_index("roll_timestamp")
        flags=self.raw.index[self.raw.roll]
        if set(flags)!=set(rolls.index): raise ValueError("Raw roll anchors and ledger differ.")
        names=raw.contract.to_numpy()
        if len(flags):
            for ts,row in rolls.iterrows():
                i=raw.index.get_loc(ts)
                if names[i]!=row.old_contract or (i+1<len(names) and names[i+1]!=row.new_contract):
                    raise ValueError("Wrong contract at roll.")
                if not np.isclose(raw.close.iloc[i],row.old_close): raise ValueError("Roll anchor price mismatch.")
                sp=self._spread([row.new_spread_points_proxy],[row.new_quote_status])[0]
                self.raw.loc[ts,["next_price","next_cost"]]=[float(row.new_close),s.commission_per_side_usd+s.multiplier_usd*(sp/2+s.extra_slippage_ticks*s.tick_size)]
        changes=names[1:]!=names[:-1]
        if not np.array_equal(changes,self.raw.roll.to_numpy()[:-1]): raise ValueError("Unrecorded contract change.")
        if (self.raw.price<=0).any() or not np.isfinite(self.raw.price).all():
            raise ValueError("Invalid raw Last prices.")

    def _simulate(self,real,target,force,liquidate_end):
        s=self.settings; raw=self.raw.loc[real]
        # Batch portfolios share native observations. No fractional contracts.
        target=np.asarray(target,dtype=float)
        if target.ndim==1: target=target[:,None]
        if len(target)!=len(real) or len(force)!=len(real) or not np.isfinite(target).all() or (np.abs(target)>1).any():
            raise ValueError("Invalid contract target array.")
        price=raw.price.to_numpy(); cost=raw.cost.to_numpy(); roll=raw.roll.to_numpy()
        new=raw.next_price.to_numpy(); new_cost=raw.next_cost.to_numpy()
        equity=np.full(target.shape[1],s.capital_usd,dtype=float); pos=np.zeros(len(equity),dtype=int)
        stopped=np.zeros(len(equity),bool); eq=np.empty(target.shape)
        mark=price[0]
        for j in range(len(real)):
            equity+=pos*s.multiplier_usd*(price[j]-mark)
            # Charge maintenance liquidation at observed close; negative balance remains ruin.
            bad=(equity<=0)|((pos!=0)&(equity<s.maintenance_margin_usd*np.abs(pos)))
            equity[bad]-=np.abs(pos[bad])*cost[j]; pos[bad]=0; stopped|=bad
            desired=np.sign(target[j])*np.floor(np.abs(target[j])*s.max_contracts+.5)
            if s.position=="long_cash": desired=np.maximum(desired,0)
            desired=np.where(stopped|force[j]|(liquidate_end and j==len(real)-1),0,desired).astype(int)
            # Require enough capital for declared initial margin and worst round of costs.
            max_open=np.floor(np.maximum(equity-np.abs(pos)*cost[j],0.)/
                              (s.initial_margin_usd+(new_cost[j] if roll[j] else cost[j]))).astype(int)
            desired=np.clip(desired,-max_open,max_open)
            if roll[j]:
                equity-=np.abs(pos)*cost[j]+np.abs(desired)*new_cost[j]
                mark=new[j]
            else:
                equity-=np.abs(desired-pos)*cost[j]
                mark=price[j]
            pos=desired
            ruined=equity<=0
            stopped|=ruined
            pos[ruined]=0
            equity[ruined]=0.
            eq[j]=np.maximum(equity,0.)/s.capital_usd
        return eq

    def replay(self,clock,real,data,targets,force,first,end,protocol,*,shadow,liquidate_end):
        # Benchmark same instrument, same declared size/margin/costs, not an adjusted-price proxy.
        target=np.column_stack([targets,np.ones(len(targets))])
        # Do not force the benchmark to cash merely because a strategy failed selection.
        eq=self._simulate(real,targets,force,liquidate_end)[:,0]
        bh=self._simulate(real,target[:,1],np.zeros(len(real),bool),liquidate_end)[:,0]
        return _equity_frame(clock,real,eq,bh,first,end),{"model":"raw contract close proxy","capital_usd":self.settings.capital_usd}

    def prepare_fold(self,adapter,fit,training,evaluation,real_history,protocol,out,exe):
        reps=fit.representatives; n=len(reps)
        if not n: return np.zeros(len(evaluation)),np.zeros(len(evaluation)),dict(status="NO_SIGNALS",weights=[])
        w=np.full(n,1/n); status="FEWER_THAN_TWO_SIGNALS"; pbo=None
        if n>=2:
            scores=adapter.scores(training,fit,training.index)
            valid=np.isfinite(scores).all(axis=1)
            if valid.any():
                start=training.index[np.flatnonzero(valid)[0]].ceil("D")
                end=training.index[-1].floor("D")
                nd=int((end-start)/pd.Timedelta("1d"))
                mask=(training.index>start)&(training.index<=end)
                grid,divisions=_grid(n)
                status="INSUFFICIENT_COMPLETE_TRAINING_DAYS"
                if grid is None: status="GRID_CAP_EXCEEDED"
                elif nd>=WINDOW_DAYS and mask.sum()>=2 and valid[mask].all():
                    # Each candidate is actually executed (integer sizing, rolls, costs,
                    # margin). No linear sleeve approximation to nonlinear sizing.
                    clock=training.index[mask]; rt=real_history[:len(training)][mask]
                    ids=(clock.asi8-start.value-1)//pd.Timedelta("1d").value
                    ends=np.r_[np.flatnonzero(np.diff(ids)),len(ids)-1]
                    ret=np.zeros((nd,len(grid)))
                    x=scores[mask].copy()
                    if self.settings.position=="long_cash": x=np.maximum(x,0.)
                    for a in range(0,len(grid),16):
                        z=x@grid[a:a+16].T
                        eq=self._simulate(rt,z,np.zeros(len(rt),bool),True)
                        daily=pd.DataFrame(eq[ends],index=ids[ends]).reindex(range(nd)).ffill().fillna(1.).to_numpy()
                        prev=np.vstack([np.ones((1,daily.shape[1])),daily[:-1]])
                        ret[:,a:a+16]=np.divide(daily,prev,out=np.ones_like(daily),where=prev>0)-1
                    dest=out/"weight_fit"; dest.mkdir(exist_ok=True)
                    ps=np.vstack([np.zeros(len(grid)),ret.cumsum(axis=0)])
                    sq=np.vstack([np.zeros(len(grid)),np.square(ret).cumsum(axis=0)])
                    length,skip=divmod(nd,PBO_BLOCKS)
                    stats=np.zeros((len(grid),2*PBO_BLOCKS+2))
                    for j in range(PBO_BLOCKS):
                        a=skip+j*length;b=a+length
                        stats[:,2*j]=ps[b]-ps[a];stats[:,2*j+1]=sq[b]-sq[a]
                    stats[:,-1]=(ret<=-1).any(axis=0)
                    pbo=pbo_from_stats(stats,nd,dest,annualization=protocol.clock.days_per_year)
                    winners=[]; rows=[]
                    for a in range(nd-WINDOW_DAYS+1):
                        b=a+WINDOW_DAYS; total=ps[b]-ps[a]
                        var=np.maximum((sq[b]-sq[a]-total*total/WINDOW_DAYS)/(WINDOW_DAYS-1),0)
                        sr=np.divide(np.sqrt(protocol.clock.days_per_year)*total/WINDOW_DAYS,np.sqrt(var),
                                     out=np.zeros_like(total),where=var>1e-24)
                        if not (var>1e-24).any(): continue
                        win=np.flatnonzero(np.abs(sr-sr.max())<=TIE_TOL); winner=grid[win].mean(axis=0)
                        winners.append(winner); rows.append(dict(start_day=a,end_day=b-1,sharpe=sr.max(),tied=len(win)))
                    pd.DataFrame(rows).to_csv(dest/"weight_windows.csv",index=False)
                    status="NO_VALID_WEIGHT_WINDOWS"
                    if winners: w=np.mean(winners,axis=0);w/=w.sum();status="TRAINED"
        history=pd.concat([training,evaluation])
        scores=adapter.scores(history,fit,evaluation.index)
        if not np.isfinite(scores).all(): raise RuntimeError("Unavailable evaluation forecast.")
        return _target(scores,self.settings.position,np.full(n,1/n)),_target(scores,self.settings.position,w),dict(status=status,weights=w.tolist(),pbo=pbo)
