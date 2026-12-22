"""BTC-factor residual reversal, using a causal and common crypto time grid."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from research.general.panel_data import bar_minutes, UniverseScreen

def _prepare_entries(z,eligible,beta_available):
    z=np.asarray(z,float); eligible=np.asarray(eligible,bool); beta_available=np.asarray(beta_available,bool)
    available=np.isfinite(z); index=np.arange(len(z))
    if not len(index):
        return z,index,np.empty(0,float),index,available,available
    last_observed=np.maximum.accumulate(np.where(available,index,-1))
    direction=np.where(last_observed>=0,-np.sign(z[np.maximum(last_observed,0)]),0.)
    direction=np.where(eligible,direction,0)
    reset=np.r_[True,direction[1:]!=direction[:-1]]
    last_reset=np.maximum.accumulate(np.where(reset,index,-1))
    observable=available & beta_available
    return np.abs(z),index,direction,last_reset,observable,eligible&observable

def _threshold_entries(prepared,threshold,*,state_required=True):
    strength,index,direction,last_reset,observable,allowed=prepared
    if not len(index): return np.empty(0,float),np.empty(0,np.int8) if state_required else None
    qualifies=allowed & (strength>=threshold)
    last_entry=np.maximum.accumulate(np.where(qualifies,index,-1))
    previous=np.r_[-1,last_entry[:-1]]
    event=qualifies & (previous<last_reset)
    entries=np.where(observable,np.where(event,direction,0),np.nan)
    state=np.where((last_entry>=last_reset)&(direction!=0),direction,0).astype(np.int8) if state_required else None
    return entries,state

def entry_states(z, eligible, beta_available, threshold):
    """Causal hysteresis; one entry until zero crossing or universe removal.
    Missing scores do not force exits and missing scores/beta cannot enter.
    """
    return _threshold_entries(_prepare_entries(z,eligible,beta_available),threshold)

def holding_samples(event,active,valid):
    """Native-bar entry/exit proxy, no P&L, sizing, funding or forced phase close.

    Retry unfilled exits at the first positive paired price; skip missed entries.
    Right-censor positions still held at the last available calibration bar.
    """
    event=np.asarray(event,bool); active=np.asarray(active,bool); valid=np.asarray(valid,bool)
    if event.ndim!=1 or event.shape!=active.shape or event.shape!=valid.shape:
        raise ValueError("Invalid holding intent arrays.")
    n=len(event); durations=[]; closed=[]
    triggers=np.flatnonzero(~active|event)
    fills=np.flatnonzero(valid)
    free=0
    for i in np.flatnonzero(event&active&valid):
        if i<free: continue
        j=np.searchsorted(triggers,i,side="right")
        if j<len(triggers):
            k=np.searchsorted(fills,triggers[j])
            if k<len(fills):
                end=int(fills[k])
                durations.append(end-i); closed.append(True); free=end
                continue
        durations.append(n-1-i); closed.append(False); break
    return durations,closed


@dataclass(frozen=True)
class ResidualStudy:
    # All experiment values are supplied by the experiment config.
    representations: tuple
    beta_days: int
    z_days: int
    universe_size: int
    min_history_fraction: float
    benchmark: str
    lookback_bars: tuple
    z_thresholds: tuple
    universe_days: int
    universe_frequency: str
    base_frequency: str
    name: str = "btc_hedged_residual_reversal"
    delistings: tuple = ()

    def __post_init__(self):
        base=bar_minutes(self.base_frequency)
        if not self.representations or len({bar_minutes(r) for r in self.representations})!=len(self.representations):
            raise ValueError("Representations must be nonempty and distinct.")
        if any(bar_minutes(r)%base for r in (*self.representations,self.universe_frequency)):
            raise ValueError("All representations and the universe clock must be multiples of the base frequency.")
        if min(self.beta_days,self.z_days)<1 or not self.benchmark:
            raise ValueError("Invalid beta/score history or benchmark.")
        for values in (self.lookback_bars,self.z_thresholds):
            if len(values)<2 or tuple(sorted(set(values)))!=tuple(values) or not np.isfinite(values).all() or min(values)<=0:
                raise ValueError("Parameter axes must be positive, finite, distinct and increasing.")
        if any(int(v)!=v for v in self.lookback_bars): raise ValueError("Lookbacks must be integral.")
        self.screen  # Validate universe configuration.
        if len({d.symbol for d in self.delistings})!=len(self.delistings) or any(
                d.symbol==self.benchmark for d in self.delistings):
            raise ValueError("Invalid or duplicate altcoin delisting.")

    def delisting(self,symbol):
        return next((d for d in self.delistings if d.symbol==symbol),None)

    def eligible_at(self,universe,symbol,times):
        allowed=universe[symbol].reindex(times.normalize()).fillna(False).set_axis(times)
        d=self.delisting(symbol)
        if d is not None: allowed=allowed & (times<d.notice)
        return allowed

    def apply_lifecycle(self,symbol,ix,events,active):
        d=self.delisting(symbol)
        if d is not None:
            # Never initiate after the public announcement, even if a coarser
            # representation signaled earlier. Exit strictly after publication.
            events=events & (ix<d.notice)
            active=active & (ix<=d.notice)
        return events,active

    @property
    def screen(self):
        return UniverseScreen(self.benchmark,self.universe_days,self.universe_size,self.min_history_fraction,self.universe_frequency)

    @property
    def axes(self):
        return {"lookback_bars":self.lookback_bars,"z_threshold":self.z_thresholds}

    @property
    def base_step(self):
        return pd.Timedelta(self.base_frequency)

    def universe(self,data):
        """At each UTC midnight, use only preceding completed days by volume."""
        if "universe_eligible" in data.columns.get_level_values(0):
            return self.screen.membership(data)
        volume=data["quote_volume"]
        n=bar_minutes(self.universe_frequency)//bar_minutes(self.base_frequency)
        if n>1:
            group=volume.resample(self.universe_frequency,closed="right",label="right")
            volume=group.sum(min_count=n).where(group.count()==n).loc[:data.index[-1]]
        return self.screen.rank(volume)

    def prices(self,data,r):
        price=data["close"]
        n,remainder=divmod(bar_minutes(r),bar_minutes(self.base_frequency))
        if n<1 or remainder:
            raise ValueError("Representation must be a whole multiple of the native bar.")
        if n>1:
            group=price.resample(r,closed="right",label="right")
            price=group.last().where(group.count()==n)
        return price.loc[:data.index[-1]]

    def _factor_pair(self,base,own,r):
        rb=base.pct_change(fill_method=None)
        n=self.beta_days*int(pd.Timedelta("1d")/pd.Timedelta(r))
        min_n=int(np.ceil(n*self.min_history_fraction))
        ri=own.pct_change(fill_method=None)
        b=rb.where(ri.notna()); a=ri.where(b.notna())
        rolla=a.rolling(n,min_periods=min_n); rollb=b.rolling(n,min_periods=min_n)
        ma=rolla.mean(); mb=rollb.mean()
        cov=(a*b).rolling(n,min_periods=min_n).mean()-ma*mb
        var=(b*b).rolling(n,min_periods=min_n).mean()-mb*mb
        beta=(cov/var.where(var>1e-14)).shift(1)
        alpha=(ma-cov/var.where(var>1e-14)*mb).shift(1)
        beta=beta.where(beta>0)
        return beta,a-alpha-beta*rb

    def factor(self,price,r,symbols=None):
        """Yield one symbol's lagged OLS beta and per-bar residuals."""
        base=price[self.benchmark]
        for symbol in (price.columns if symbols is None else symbols):
            if symbol==self.benchmark: continue
            beta,residual=self._factor_pair(base,price[symbol],r)
            yield symbol,beta,residual

    def shared_selection_identity(self):
        """Explicit opt-in: this exact provider's observations do not depend on side."""
        from dataclasses import asdict
        if type(self) is not ResidualStudy: return None
        return asdict(self)

    def _holding_symbol(self,job):
        r,base,own,eligible,valid,ix,when,configs,n,min_n=job
        beta,residual=self._factor_pair(base,own,r)
        scores={}
        for k in {int(v["lookback_bars"]) for v in configs.values()}:
            cumulative=residual.rolling(k,min_periods=k).sum()
            prev=cumulative.rolling(n,min_periods=min_n)
            scores[k]=(cumulative-prev.mean().shift(1))/prev.std().shift(1).where(lambda s:s>1e-12)
        result={}
        # Reuse the threshold-independent reset state for each lookback.
        prepared={k:_prepare_entries(z,eligible,beta.notna()) for k,z in scores.items()}
        for c,v in configs.items():
            ev,states=_threshold_entries(prepared[int(v["lookback_bars"])],v["z_threshold"])
            for side in (-1,1):
                events=pd.Series(ev==side,index=when).reindex(ix,fill_value=False).to_numpy()
                active=pd.Series(states==side,index=when).reindex(ix,method="ffill",fill_value=False).to_numpy(bool)
                events,active=self.apply_lifecycle(own.name,ix,events,active)
                result[c,side]=holding_samples(events,active,valid)
        return result

    def holding_durations(self,data,r,configs):
        """Actual intended entry/exit timing using the native-bar fill proxy.

        Independent pair diagnostics; no funding, capital limits or liquidation.
        All signal calculations use only the supplied calibration prefix.
        """
        data=data.copy(deep=False); data.index=data.index.as_unit("ns")
        native=data["close"]; ix=native.index
        if len(ix)>1 and not np.all(np.diff(ix.asi8)==self.base_step.value):
            raise ValueError("Holding-duration calibration requires the dense native-bar clock.")
        price=self.prices(data,r); times=price.index
        # The same representation score and universe rules as observe/execute.
        universe=self.universe(data)
        days=times.normalize()
        retained=universe.reindex(days.unique()).fillna(False)
        def eligibility(symbol): return self.eligible_at(universe,symbol,times)
        n=self.z_days*int(pd.Timedelta("1d")/pd.Timedelta(r))
        min_n=int(np.ceil(n*self.min_history_fraction))
        result={(c,side):([],[]) for c in configs for side in (-1,1)}
        symbols=[c for c in retained if c in price and retained[c].any()]
        base_ok=native[self.benchmark].notna()&(native[self.benchmark]>0)
        when=times+self.base_step
        from research.general.runtime import ordered_map
        jobs=((r,price[self.benchmark],price[symbol],eligibility(symbol),
               (base_ok&native[symbol].notna()&(native[symbol]>0)).to_numpy(),
               ix,when,configs,n,min_n) for symbol in symbols)
        for part in ordered_map(self._holding_symbol,jobs,parallel=len(symbols)>=4 and len(ix)>=2000):
            for key,(h,e) in part.items():
                result[key][0].extend(np.asarray(h)* (self.base_step/pd.Timedelta("1h"))); result[key][1].extend(e)
        return result

    def _observe_symbol(self,job):
        r,base,own,eligible,lookbacks,configs,horizons,future,n,min_n,start=job
        times=own.index
        beta,residual=self._factor_pair(base,own,r)
        active=eligible&beta.notna()
        if start is not None: active &= times>=start
        if not active.any(): return None
        z={}
        for k in lookbacks:
            cumulative=residual.rolling(k,min_periods=k).sum()
            prev=cumulative.rolling(n,min_periods=min_n)
            z[k]=(cumulative-prev.mean().shift(1))/prev.std().shift(1).where(lambda s:s>1e-12)

        active &= pd.DataFrame(z).notna().any(axis=1)
        targets={}
        for h in horizons:
            steps=int(pd.Timedelta(h)/pd.Timedelta(r))
            # Both close endpoints and all intervening representation bars
            # must exist. Hedge is fixed at the signal's lagged beta.
            valid=own.notna()&base.notna()
            full=valid.iloc[::-1].rolling(steps+1,min_periods=steps+1).sum().iloc[::-1]==steps+1
            targets[h]=((own.shift(-steps)/own-1-beta*future[h])/(1+beta)).where(full)
        active &= pd.DataFrame(targets).notna().all(axis=1)
        if not active.any(): return None
        mask=active.to_numpy()
        scores=np.empty((int(mask.sum()),len(configs)),dtype=np.float32)
        allowed=eligible.to_numpy()
        beta_ok=beta.notna().to_numpy()
        # One prepared lookback at a time avoids retaining 5 arrays for every
        # fine lookback. Output columns use the original configuration order.
        columns={}
        for j,v in enumerate(configs.values()):
            columns.setdefault(int(v["lookback_bars"]),[]).append((j,v["z_threshold"]))
        for k,items in columns.items():
            prepared=_prepare_entries(z[k],allowed,beta_ok)
            for j,threshold in items:
                scores[:,j]=_threshold_entries(prepared,threshold,state_required=False)[0][mask]
        return own.name,scores,pd.DataFrame(targets).to_numpy()[mask],times[mask]

    def observe_subset(self,data,r,configs,horizons,start=None,*,selected):
        """Projection of full observations, preserving ALL lookbacks and horizons in row eligibility."""
        # Do not opt a subclass with a different observation contract into this shortcut.
        if type(self) is not ResidualStudy:
            X,Y=self.observe(data,r,configs,horizons,start)
            return X.loc[:,list(selected)],Y
        return self._observe(data,r,configs,horizons,start,selected=selected)

    def observe(self,data,r,configs,horizons,start=None):
        return self._observe(data,r,configs,horizons,start)

    def _observe(self,data,r,configs,horizons,start=None,*,selected=None):
        # Pandas/Arrow may use ms, us or ns timestamps. Normalize the clock
        # without altering wall time or copying the price/volume buffers.
        data=data.copy(deep=False)
        data.index=data.index.as_unit("ns")
        print(f"      {r}: preparing {len(configs) if selected is None else len(selected):,} observation columns",flush=True)
        price=self.prices(data,r)
        if self.benchmark not in price: raise ValueError(f"{self.benchmark} missing from price panel.")
        universe=self.universe(data)
        times=price.index
        daily=times.normalize()
        retained=universe.reindex(daily.unique()).fillna(False)
        def eligibility(symbol): return self.eligible_at(universe,symbol,times)
        lookbacks=sorted({int(v["lookback_bars"]) for v in configs.values()})
        if any(int(v["lookback_bars"])!=v["lookback_bars"] or int(v["lookback_bars"])<1 or v["z_threshold"]<=0 for v in configs.values()):
            raise ValueError("Invalid residual parameters.")
        # Keep ALL lookbacks for the original common row mask. Only project
        # the threshold columns after the full bank has been validated.
        if selected is not None:
            if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(configs):
                raise ValueError("Invalid subset of observation columns.")
            configs={c:configs[c] for c in selected}
        min_n=int(np.ceil(self.z_days*pd.Timedelta("1d")/pd.Timedelta(r)*self.min_history_fraction))
        n=int(self.z_days*pd.Timedelta("1d")/pd.Timedelta(r))
        base=price[self.benchmark]
        future={}
        for h in horizons:
            steps,remainder=divmod(pd.Timedelta(h).value,pd.Timedelta(r).value)
            if steps<1 or remainder: raise ValueError("Forecast horizon is not a whole representation bar.")
            future[h]=base.shift(-steps)/base-1
        from research.general.runtime import ordered_map
        from research.general.panel_observations import assemble
        selected=[c for c in retained if c in price and retained[c].any()]
        jobs=((r,base,price[symbol],eligibility(symbol),lookbacks,configs,horizons,future,n,min_n,start)
              for symbol in selected)
        per_asset_bytes=max(1,len(times)*(len(configs)*4+len(horizons)*8+64))
        max_pending=max(1,384*1024**2//per_asset_bytes)
        # Disk-backed sorted observation arrays at higher frequencies. Avoid
        # retaining all worker outputs plus a concatenate and sort copy.
        estimated=len(times)*min(self.universe_size,len(selected))*(len(configs)*4+len(horizons)*8)
        spill=estimated>64*1024**2
        parts=ordered_map(self._observe_symbol,jobs,
                parallel=len(selected)>=4 and len(times)*len(configs)>=50000,
                max_pending=max_pending)
        # Report progress as workers actually return; a full per-symbol panel
        # can take a while, especially with disk-backed sorting.
        def progress():
            from time import monotonic
            last=monotonic()
            for i,part in enumerate(parts,1):
                now=monotonic()
                if i==1 or i==len(selected) or now-last>=20:
                    print(f"      {r}: observations {i}/{len(selected)} assets",flush=True)
                    last=now
                yield part
            print(f"      {r}: assembling chronological observations",flush=True)
        X,Y=assemble(progress(),list(configs),list(horizons),spill=spill)
        print(f"      {r}: {len(X):,} eligible asset/time observations, {X.shape[1]:,} settings",flush=True)
        return X,Y


def _execution_symbol(job):
    study,r,params,side,ix,base,own,eligible=job
    beta,residual=study._factor_pair(base,own,r)
    bars_per_day=int(pd.Timedelta("1d")/pd.Timedelta(r))
    window=study.z_days*bars_per_day
    minimum=int(np.ceil(window*study.min_history_fraction))
    cumulative=residual.rolling(int(params["lookback_bars"]),min_periods=int(params["lookback_bars"])).sum()
    prev=cumulative.rolling(window,min_periods=minimum)
    z=(cumulative-prev.mean().shift(1))/prev.std().shift(1).where(lambda s:s>1e-12)
    ev,states=entry_states(z,eligible,beta.notna(),params["z_threshold"])
    when=own.index+study.base_step
    entries=pd.Series(ev==side,index=when).reindex(ix,fill_value=False).to_numpy()
    active=pd.Series(states==side,index=when).reindex(ix,method="ffill",fill_value=False).to_numpy(bool)
    entries,active=study.apply_lifecycle(own.name,ix,entries,active)
    betas=beta.set_axis(when).reindex(ix).to_numpy(float)
    return entries,active,betas


def execution_intents(study,data,r,params,side,prices,universe):
    """Causal entries and held state, on the native-bar execution clock.

    Only completed representation-bar entries qualify. On a representation
    without a new close, its last state persists. Entry beta is not recomputed
    at fill; quantities preserve that hedge ratio at entry.
    """
    ix=prices.index
    symbols=[s for s in prices if s!=study.benchmark]
    price=study.prices(data,r)
    days=price.index.normalize()
    m=len(symbols);n=len(ix)
    from research.general.resource_arrays import work_array
    entries=work_array((n,m),bool,fill=False);active=work_array((n,m),bool,fill=False)
    betas=work_array((n,m),float,fill=np.nan)
    from research.general.runtime import ordered_map
    jobs=((study,r,params,side,ix,price[study.benchmark],price[symbol],study.eligible_at(universe,symbol,price.index))
          for symbol in symbols)
    for j,(ev,held,hedge) in enumerate(ordered_map(_execution_symbol,jobs,
                      parallel=len(symbols)>=4 and len(price)>=2000)):
        entries[:,j]=ev;active[:,j]=held;betas[:,j]=hedge
    return entries,active,betas


def _execution_factor(job):
    study,r,base,own=job
    beta,residual=study._factor_pair(base,own,r)
    return beta.to_numpy(float),residual.to_numpy(float)


def _execution_score(job):
    residual,lookback,window,minimum=job
    cumulative=pd.Series(residual).rolling(lookback,min_periods=lookback).sum()
    prior=cumulative.rolling(window,min_periods=minimum)
    return ((cumulative-prior.mean().shift(1))/prior.std().shift(1).where(lambda s:s>1e-12)).to_numpy()


class ExecutionFeatures:
    """One bounded, column-written factor cache per representation; one
    standardized score cache per lookback. No future observations added."""
    def __init__(self,study,data,r,ix,symbols,universe):
        from research.general.resource_arrays import work_array
        from research.general.runtime import ordered_map
        self.study=study;self.r=r;self.ix=ix;self.symbols=symbols;self.universe=universe
        price=study.prices(data,r)
        self.times=price.index
        self.when=self.times+study.base_step
        shape=(len(price),len(symbols))
        self.beta=work_array(shape,float,order="F")
        self.residual=work_array(shape,float,order="F")
        self.native_beta=work_array((len(ix),len(symbols)),float,order="F")
        base=price[study.benchmark]
        jobs=((study,r,base,price[symbol]) for symbol in symbols)
        for j,(b,e) in enumerate(ordered_map(_execution_factor,jobs,parallel=len(symbols)>=4 and len(price)>=2000)):
            self.beta[:,j]=b;self.residual[:,j]=e
            self.native_beta[:,j]=pd.Series(b,index=self.when).reindex(ix).to_numpy(float)
        self.lookback=None;self.z=None

    def intents(self,params,side):
        from research.general.resource_arrays import work_array,row_major
        from research.general.runtime import ordered_map
        lookback=int(params["lookback_bars"])
        if self.lookback!=lookback:
            self.z=None
            self.z=work_array(self.residual.shape,float,order="F")
            window=self.study.z_days*int(pd.Timedelta("1d")/pd.Timedelta(self.r))
            minimum=int(np.ceil(window*self.study.min_history_fraction))
            jobs=((self.residual[:,j],lookback,window,minimum) for j in range(len(self.symbols)))
            for j,z in enumerate(ordered_map(_execution_score,jobs,parallel=len(self.symbols)>=4 and len(self.times)>=2000)):
                self.z[:,j]=z
            self.lookback=lookback
        shape=(len(self.ix),len(self.symbols))
        entries=work_array(shape,bool,order="F");active=work_array(shape,bool,order="F")
        for j,s in enumerate(self.symbols):
            eligible=self.study.eligible_at(self.universe,s,self.times)
            ev,states=entry_states(self.z[:,j],eligible,~np.isnan(self.beta[:,j]),params["z_threshold"])
            e=pd.Series(ev==side,index=self.when).reindex(self.ix,fill_value=False).to_numpy()
            a=pd.Series(states==side,index=self.when).reindex(self.ix,method="ffill",fill_value=False).to_numpy(bool)
            entries[:,j],active[:,j]=self.study.apply_lifecycle(s,self.ix,e,a)
        return row_major(entries),row_major(active),self.native_beta


@dataclass(frozen=True)
class ResidualPerpetualLedger:
    study: ResidualStudy
    settings: object
    side: int

    def _funding(self,data_start,end):
        from research.general.perpetual_sleeves import read_funding
        q=read_funding(self.settings.funding_root,data_start-pd.Timedelta(days=2),
                       end,self.settings.funding_timestamp_unit)
        for d in self.study.delistings:
            q=q.loc[~((q.symbol==d.symbol)&(q.funding_time>=d.deadline))]
        return q

    def funding_fingerprint(self,data_start,end):
        import hashlib
        q=self._funding(data_start,end)
        return hashlib.sha256(pd.util.hash_pandas_object(q,index=True).to_numpy().tobytes()).hexdigest()

    def __call__(self,data,fit,start,end,out):
        from pathlib import Path
        from research.general.pipeline import ExecutionBlocked
        from research.general.perpetual_sleeves import funding_arrays,first_funding_indices,phase_returns
        from research.general.perpetual_native import replay_pairs_native
        from research.general.ledger_checkpoints import RepresentativeCheckpoints,write_json
        from dataclasses import asdict
        import hashlib,json
        from time import perf_counter
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        data=data.loc[:end].copy(deep=False)
        data.index=data.index.as_unit("ns")
        print(f"    {out.name}: preparing universe and native clock",flush=True)
        universe=self.study.universe(data)
        # Restrict to assets that were eligible in this historical prefix, not
        # an ex-post surviving universe. Deterministic lexicographic fill order.
        symbols=[self.study.benchmark]+sorted(s for s in universe if universe[s].any())
        prices=data["close"]
        ix=pd.date_range(start+self.study.base_step,end,freq=self.study.base_step).as_unit("ns")
        if not len(ix) or not ix.isin(prices.index).all():
            raise ExecutionBlocked("Missing native-bar phase clock.")
        # Funding only read if a plateau survived. No data beyond this ledger's
        # end or the sealed development cutoff can enter the ledger.
        print(f"    {out.name}: reading historical funding",flush=True)
        q=self._funding(data.index[0],end)
        print(f"    {out.name}: loaded {len(q):,} funding events",flush=True)
        # Bind checkpoints to the exact data, execution code, funding events
        # and frozen representatives. Legacy artifacts have no such sidecars.
        manifest_path=out.parent.parent/"manifest.json"
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            data_hash=manifest["data_hash"]; code=manifest["code"]
        else:
            from research.general.resource_arrays import panel_digest
            from research.general.pipeline import _scope_identity
            data_hash=panel_digest(data);code=_scope_identity(None)
        phase=dict(data_hash=data_hash,code=code,start=str(start),end=str(end),study=asdict(self.study),
                   settings=asdict(self.settings),side=self.side,symbols=symbols,
                   candidates=[(r,c,fit.bank[c]["value"]) for r,c in fit.representatives],
                   funding=hashlib.sha256(pd.util.hash_pandas_object(q,index=True).to_numpy().tobytes()).hexdigest())
        phase_path=out/"phase_identity.json"
        from research.general.ledger_checkpoints import identity
        if phase_path.exists() and identity(json.loads(phase_path.read_text()))!=identity(phase):
            raise ValueError(f"Execution phase identity changed: {phase_path}")
        write_json(phase_path,phase)
        days=pd.date_range(start+pd.Timedelta(days=1),end,freq="D")
        checkpoint=RepresentativeCheckpoints(out,phase,days)
        daily={};reports={};remaining=[]
        labels=[f"{r}|{c}" for r,c in fit.representatives]
        for r,c in fit.representatives:
            label=f"{r}|{c}";cached=checkpoint.read(label)
            if cached is None: remaining.append((r,c))
            else: daily[label],reports[label]=cached
        total=len(labels)
        print(f"    {out.name}: {len(daily)}/{total} representative ledgers recovered",flush=True)
        if remaining:
            prep=perf_counter()
            rate,seen,fresh=funding_arrays(q,ix,symbols,frequency=self.study.base_frequency)
            first_funding=first_funding_indices(q,ix,symbols)
            deadlines=np.array([ix.searchsorted(self.study.delisting(s).deadline)
                                if self.study.delisting(s) else len(ix) for s in symbols[1:]],dtype=int)
            from research.general.resource_arrays import work_array,row_major
            p=work_array((len(ix),len(symbols)),float,order="F")
            zero_volume=work_array(p.shape,bool,order="F")
            for j,s in enumerate(symbols):
                p[:,j]=prices[s].reindex(ix).to_numpy(float)
                zero_volume[:,j]=data["quote_volume"][s].reindex(ix).eq(0).to_numpy()
            p=row_major(p);zero_volume=row_major(zero_volume)
            print(f"    {out.name}: common input arrays ready in {perf_counter()-prep:.1f}s",flush=True)
            # Sleeves are independent. Group execution by representation and
            # lookback to reuse features; restore original order in all outputs.
            ordered=sorted(remaining,key=lambda rc:(rc[0],int(fit.bank[rc[1]]["value"]["lookback_bars"])))
            features=None
            for r,c in ordered:
                label=f"{r}|{c}";beg=perf_counter()
                print(f"    {out.name}: {len(daily)+1}/{total} {label}",flush=True)
                if features is None or features.r!=r:
                    features=None
                    features=ExecutionFeatures(self.study,data,r,ix,symbols[1:],universe)
                ev,active,beta=features.intents(fit.bank[c]["value"],self.side)
                ready=perf_counter()
                try:
                    curve,details=replay_pairs_native(p,ev,active,beta,rate,seen,fresh,self.side,self.study.universe_size,
                                              self.settings.cost,self.settings.maintenance_fraction,close_before_boundary=True,
                                              frequency=self.study.base_frequency,
                                              first_funding=first_funding,delisting_indices=deadlines,
                                              symbols=symbols,index=ix,zero_volume=zero_volume,
                                              allow_missing_funding_price_proxy=self.settings.allow_missing_funding_price_proxy)
                except ExecutionBlocked as exc:
                    write_json(out/"execution_blocked.json",dict(representative=label,reason=str(exc),phase_start=str(start),phase_end=str(end)))
                    raise ExecutionBlocked(f"{label} ({start} to {end}): {exc}") from exc
                series=phase_returns(curve,ix,start,end)
                checkpoint.write(label,series,details)
                daily[label]=series;reports[label]=details
                print(f"    {out.name}: {len(daily)}/{total} saved | features {ready-beg:.1f}s | replay + checkpoint {perf_counter()-ready:.1f}s",flush=True)
                del ev,active,beta,curve
        df=pd.DataFrame({label:daily[label] for label in labels})
        tmp=out/"sleeve_daily_returns.tmp"
        df.to_csv(tmp);tmp.replace(out/"sleeve_daily_returns.csv")
        write_json(out/"ledger_summary.json",[dict(representative=label,**reports[label]) for label in labels])
        return df
