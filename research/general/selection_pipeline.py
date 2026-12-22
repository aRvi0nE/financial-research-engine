"""One mandatory discovery -> refinement -> confirmation -> grouping gate.

Both persistent and session observation adapters implement the same contract.
The engine controls the split, planning, inference, and selection, never an
individual strategy. No coarse-screen result can become a SelectedFit.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import json
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
from .parameter_refinement import (AxisRefinement, RefinementSpec, full_axes,
    coarse_configs, neighborhood_plan, refined_plateaus)
from .signal_study import SignalPanel, forward_returns, redundancy_filter
from .inference import test_family
from .forecasts import forecasts_at, fixed_representations
from .spec import StrategySpec
from research import cusum, sampling
from research.market_sampling import rank_market_sampling
from research.prices import validate_prices

class InsufficientHistory(ValueError):
    """No statistical conclusion; not equivalent to a failed hypothesis."""

@dataclass(frozen=True)
class SessionStrategy:
    study: object
    refinement: RefinementSpec
    # Declared provider uses actual session/observation deadlines.
    version: str = "1"

    @property
    def name(self): return self.study.name

@dataclass(frozen=True)
class PanelStrategy:
    """Synchronized cross-instrument observations with declared forward targets.

    Provider returns (forecast DataFrame, target DataFrame) using a sorted
    unique (timestamp, instrument) index. All candidates share the same target
    definition within each representation.
    """
    study: object
    refinement: RefinementSpec
    loader: object
    identity: dict
    version: str = "1"

    @property
    def name(self): return self.study.name

@dataclass
class Grid:
    name: str
    study: object
    refinement: RefinementSpec
    value: object
    reference: object | None = None

@dataclass
class SelectedFit:
    status: str
    bank: dict
    representatives: tuple
    frozen: dict
    selection_features: dict
    summary: dict

def stamp(value):
    return pd.Timestamp(value).isoformat()

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+"\n")

def target_returns(close, events, windows, protocol, deadline=None):
    if not protocol.clock.market:
        return forward_returns(close,events,windows,deadline)
    if deadline is not None:
        raise ValueError("A real session deadline must be applied on its own actual clock.")
    loc=close.index.get_indexer(events)
    if (loc<0).any(): raise ValueError("Event absent from native series.")
    y=np.full((len(loc),len(windows)),np.nan); v=close.to_numpy(float)
    day=pd.Timedelta("1d").value
    for j,h in enumerate(windows):
        numer=pd.Timedelta(h).value*protocol.clock.observations_per_day
        n,remainder=divmod(numer,day)
        if remainder or n<1:
            raise ValueError(f"{h} is not a positive whole number of native observations.")
        end=loc+n; ok=end<len(v)
        y[ok,j]=v[end[ok]]/v[loc[ok]]-1.
    return pd.DataFrame(y,index=events,columns=list(windows))

class PersistentAdapter:
    sparse=False
    def __init__(self,strategy,protocol):
        self.strategy=strategy; self.protocol=protocol
        self.representations=tuple(strategy.frequencies)
        if protocol.clock.market and set(self.representations)!=set(protocol.clock.observations_per_bar):
            raise ValueError("Clock must declare every requested representation.")
        self.grids=[]
        for sw in strategy.sweeps:
            if len(sw.values)<protocol.min_plateau or sw.coordinate_to_value is None:
                raise ValueError(f"Sweep {sw.name} needs explicit coordinate_to_value and at least three coarse points.")
            # A mapping must reproduce coarse points, not merely generate plausible labels.
            if any(sw.coordinate_to_value(x)!=v for x,v in zip(sw.coordinates,sw.values)):
                raise ValueError(f"Sweep mapper changes coarse parameters: {sw.name}")
            if sw.reference_values is not None and (sw.coordinate_to_reference is None or any(
                sw.coordinate_to_reference(x)!=v for x,v in zip(sw.coordinates,sw.reference_values))):
                raise ValueError("Declare the matching reference mapper.")
            horizons=tuple(h for h in protocol.horizons if sw.return_horizon_days is None or
                           pd.Timedelta(h)==pd.Timedelta(days=sw.return_horizon_days))
            if not horizons: raise ValueError("Matched sweep horizon absent from protocol.")
            study=SimpleNamespace(axes={"coordinate":sw.coordinates},representations=self.representations,
                       return_windows=horizons,min_plateau=protocol.min_plateau)
            rule=AxisRefinement(scale=sw.refinement_scale,integer=sw.refinement_integer)
            ref=RefinementSpec({"coordinate":rule})
            g=Grid(sw.name,study,ref,lambda x,sw=sw:sw.coordinate_to_value(x["coordinate"]),
                   None if sw.reference_values is None else lambda x,sw=sw:sw.coordinate_to_reference(x["coordinate"]))
            self.grids.append(g)
    def allowed(self,r,value):
        return self.strategy.parameter_allowed is None or self.strategy.parameter_allowed(r,value)
    def freeze(self,data,out):
        p=self.protocol
        kwargs=dict(frequencies=self.representations,calibration_fraction=p.calibration_fraction,
                    adaptive_days=p.adaptive_days,return_bars=True)
        try:
            if p.clock.market:
                rank,bars=rank_market_sampling(data.reset_index(),**kwargs,
                    observations_per_day=p.clock.observations_per_day,observations_per_bar=p.clock.observations_per_bar,
                    market_week_days=p.clock.week_days,market_month_days=p.clock.month_days)
            else: rank,bars=sampling.rank_sampling(data.reset_index(),**kwargs)
        except ValueError as exc:
            if any(x in str(exc).lower() for x in ("insufficient","no market-time sampling","no sampling","no valid","no completed")):
                raise InsufficientHistory(str(exc)) from exc
            raise
        rank.to_csv(out/"sampling_ranking.csv",index=False)
        # Compare discovery ranking's bars to the frozen continuation.
        record=rank.attrs
        end=pd.Timestamp(record["evaluation_end"])
        rebuilt=fixed_representations(data.loc[:end].reset_index(),record,[(r,"") for r in bars])
        for r,v in bars.items():
            pd.testing.assert_series_equal(v,rebuilt[r],check_names=False,check_freq=False)
        return record
    def _bars(self,data,frozen):
        return fixed_representations(data.reset_index(),frozen,[(r,"") for r in self.representations
                 if frozen["selected_methods"].get(r) is not None])
    def observations(self,data,frozen,bank,start=None):
        p=self.protocol
        try:
            ev=cusum.generate_events(data,span=p.cusum_span,threshold=p.cusum_threshold,
                        start=frozen["calibration_end"])
        except ValueError as exc:
            if "volatility" in str(exc).lower() or "at least" in str(exc).lower():
                raise InsufficientHistory(str(exc)) from exc
            raise
        times=pd.DatetimeIndex(ev.timestamp).as_unit("ns")
        if start is not None: times=times[times>=start]
        # All persistent hypotheses share identical complete endpoints.
        Y=target_returns(data.close,times,p.horizons,p).dropna(how="any")
        bars=self._bars(data,frozen)
        cols={}; refs={}
        for r,b in bars.items():
            ids=[c for c,item in bank.items() if self.allowed(r,item["value"])]
            if not ids: continue
            close=validate_prices(b)
            if not len(close): continue
            X=forecasts_at(close,self.strategy,[bank[c]["value"] for c in ids],Y.index,"right")
            cols[r]=pd.DataFrame(X,index=Y.index,columns=ids).dropna(axis=1,how="all")
            if self.strategy.reference_forecast is not None:
                # Match original direction gate on same observations and horizons.
                q=close.index.searchsorted(Y.index,side="right")-1
                from .forecasts import checked_forecast
                res=np.full((len(Y),len(ids)),np.nan)
                for j,c in enumerate(ids):
                    arr=checked_forecast(close,self.strategy.reference_forecast,bank[c]["reference"])
                    res[q>=0,j]=arr[q[q>=0]]
                refs[r]=pd.DataFrame(res,index=Y.index,columns=ids).dropna(axis=1,how="all")
        common=Y.index
        for X in (*cols.values(),*refs.values()):
            if X.shape[1]: common=common.intersection(X.dropna().index)
        panels={r:X.loc[common] for r,X in cols.items() if X.shape[1]}
        references={r:X.loc[common] for r,X in refs.items() if X.shape[1] and r in panels}
        targets={r:Y.loc[common] for r in panels}
        return panels,targets,references
    def scores(self,data,fit,query,side="left"):
        if not fit.representatives: return np.empty((len(query),0))
        bars=self._bars(data,fit.frozen)
        result=np.empty((len(query),len(fit.representatives)))
        for r in dict.fromkeys(r for r,c in fit.representatives):
            positions=[i for i,(rr,c) in enumerate(fit.representatives) if rr==r]
            ids=[fit.representatives[i][1] for i in positions]
            close=validate_prices(bars[r])
            vals=[fit.bank[c]["value"] for c in ids]
            # Guard prefix invariance, including clock-aware forecast providers.
            old=fit.selection_features[r][ids]
            known=forecasts_at(close,self.strategy,vals,old.index,"right")
            if not np.allclose(known,old.to_numpy(),rtol=1e-12,atol=1e-12,equal_nan=True):
                raise RuntimeError("Forecast history changed when extended.")
            result[:,positions]=forecasts_at(close,self.strategy,vals,query,side)
        return result

class SessionAdapter:
    sparse=True
    def __init__(self,plugin,protocol):
        if protocol.clock.market:
            raise ValueError("Session observations require actual UTC session clock. Do not silently reinterpret deadlines.")
        self.strategy=plugin; self.protocol=protocol
        s=plugin.study
        # The provider owns its session constraint, not the forecast horizon.
        self.representations=tuple(s.representations)
        self.grids=[Grid(s.name,SimpleNamespace(axes=s.axes,representations=self.representations,
                      return_windows=protocol.horizons,min_plateau=protocol.min_plateau),
                      plugin.refinement,lambda v:v)]
    def allowed(self,r,value): return True
    def freeze(self,data,out):
        # The provider's fixed session representation plan is its explicit adapter.
        return {"observation_policy":"strategy-declared session provider"}
    def observations(self,data,frozen,bank,start=None):
        panels={}; targets={}
        configs={c:item["value"] for c,item in bank.items()}
        for r in self.representations:
            try:
                panel=self.strategy.study.observe(data,r,configs)
            except ValueError as exc:
                if "no valid observations" in str(exc).lower():
                    continue
                raise
            if list(panel.signals.columns)!=list(configs): raise ValueError("Provider changed candidates.")
            ix=panel.signals.index
            if len(ix) and (not ix.is_monotonic_increasing or ix.has_duplicates or ix[-1]>data.index[-1]):
                raise ValueError("Causal session observation contract violated.")
            if start is not None:
                keep=ix>=start
                panel=SignalPanel(panel.signals.loc[keep],None if panel.target_deadline is None else panel.target_deadline[keep])
            if len(panel.signals):
                panels[r]=panel.signals
                targets[r]=target_returns(data.close,panel.signals.index,self.protocol.horizons,self.protocol,panel.target_deadline)
        return panels,targets,{}

class PanelAdapter:
    sparse=True
    def __init__(self,plugin,protocol,horizons_by_rep=None):
        if protocol.clock.market:
            raise ValueError("Synchronized panel requires a common UTC clock.")
        self.strategy=plugin; self.protocol=protocol
        s=plugin.study
        self.representations=tuple(s.representations)
        self.horizons_by_rep=({r:protocol.horizons for r in self.representations}
                              if horizons_by_rep is None else horizons_by_rep)
        self.grids=[Grid(s.name,SimpleNamespace(axes=s.axes,representations=self.representations,
                      return_windows=protocol.horizons,min_plateau=protocol.min_plateau),
                      plugin.refinement,lambda v:v)]
    def allowed(self,r,value): return True
    def freeze(self,data,out):
        return {"observation_policy":"strategy-declared synchronized panel",**self.strategy.identity}
    def observations(self,data,frozen,bank,start=None,*,projection=None):
        panels={}; targets={}
        configs={c:item["value"] for c,item in bank.items()}
        for r in self.representations:
            horizons=self.horizons_by_rep[r]
            if not horizons or (projection is not None and r not in projection): continue
            ids=list(configs) if projection is None else projection[r]
            subset=getattr(self.strategy.study,"observe_subset",None)
            if projection is not None and callable(subset):
                X,Y=subset(data,r,configs,horizons,start,selected=ids)
            else:
                X,Y=self.strategy.study.observe(data,r,configs,horizons,start)
                if projection is not None: X=X.loc[:,ids]
            ix=X.index
            if (not isinstance(ix,pd.MultiIndex) or ix.names!=["timestamp","instrument"] or
                not X.index.equals(Y.index) or ix.has_duplicates or not ix.is_monotonic_increasing or
                list(X.columns)!=ids or list(Y.columns)!=list(horizons)):
                raise ValueError("Invalid synchronized panel observation contract.")
            t=ix.get_level_values("timestamp")
            if len(t) and (t.tz is None or t.hasnans or t[0]<data.index[0] or
                           t[-1]>data.index[-1] or (start is not None and t[0]<start) or
                           not t.unique().isin(data.index).all()):
                raise ValueError("Panel observation timestamps must belong to the supplied source clock and phase.")
            if len(X):
                panels[r]=X; targets[r]=Y
        return panels,targets,{}

def make_adapter(strategy,protocol):
    if protocol.holding_time_horizons and (not isinstance(strategy,PanelStrategy) or
            not callable(getattr(strategy.study,"holding_durations",None))):
        raise ValueError("Adaptive horizons require a declared panel holding-duration provider.")
    if isinstance(strategy,StrategySpec): return PersistentAdapter(strategy,protocol)
    if isinstance(strategy,SessionStrategy): return SessionAdapter(strategy,protocol)
    if isinstance(strategy,PanelStrategy): return PanelAdapter(strategy,protocol)
    raise TypeError("Register a persistent StrategySpec or SessionStrategy adapter, not an orchestration script.")

def _entries(grid,coords):
    return {c:dict(coordinates=v,value=grid.value(v),reference=None if grid.reference is None else grid.reference(v),
                   sweep=grid.name) for c,v in coords.items()}

def _validate_grid(grid):
    axes=full_axes(grid.study,grid.refinement)
    # No rounding may count physically identical parameters as multiple fine points.
    from itertools import product
    vals=[grid.value(dict(zip(axes,point))) for point in product(*axes.values())]
    if len(set(map(repr,vals)))!=len(vals): raise ValueError("Fine coordinates map to duplicate effective parameters.")
    if any(v.subdivisions!=5 for v in grid.refinement.axes.values()):
        raise ValueError("Current protocol requires exactly four interior points per interval.")
    return axes

def _passed(t,p,refs=None):
    columns=["representation","candidate_id","future_window"]
    if t.empty: return pd.DataFrame(columns=columns+["significant_positive"])
    x=t[t.contrast.isin(p.required_contrasts)]
    gate=x.groupby(columns,sort=False).significant_positive.all().reset_index()
    counts=x.groupby(columns,sort=False).contrast.nunique().reset_index(name="contrast_count")
    gate=gate.merge(counts,on=columns,validate="one_to_one")
    gate["significant_positive"] &= gate.contrast_count.eq(len(p.required_contrasts))
    if refs is not None:
        g=refs[refs.contrast.eq("directional")][columns+["significant_positive"]].rename(columns={"significant_positive":"reference_pass"})
        gate=gate.merge(g,on=columns,how="left",validate="one_to_one")
        gate["significant_positive"] &= gate.reference_pass.fillna(False)
    return gate

def _reference_test(refs,targets,bank,p,required=False):
    from dataclasses import replace
    if not refs:
        return pd.DataFrame(columns=["representation","candidate_id","future_window","contrast","significant_positive"]) if required else None
    # Deduplicate identical reference settings, like historical general engine.
    mapping={}; refpanels={}; plan=[]
    for r,X in refs.items():
        seen={}
        for c in X:
            key=repr(bank[c]["reference"])
            if key not in seen: seen[key]=c
            mapping[(r,c)]=seen[key]
        refpanels[r]=X[list(seen.values())]
        plan.extend((r,c,h) for c in refpanels[r] for h in p.horizons)
    t=test_family(refpanels,targets,plan,replace(p,contrasts=("directional",),required_contrasts=("directional",),joint_refinement_contrasts=()))
    by={(r,c,h):row for (r,c,h),row in zip(t[["representation","candidate_id","future_window"]].itertuples(index=False,name=None),t.to_dict("records"))}
    return pd.DataFrame([{**by[(r,v,h)],"candidate_id":c} for (r,c),v in mapping.items() for h in p.horizons])

def select_fit(data,adapter,protocol,out,*,saved=None,shared_key=None,grouping_source=None):
    """Only supplied prefix; no evaluation or holdout argument exists."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    p=protocol
    prior=None
    if saved is not None:
        from . import selection_reuse as cache
        saved=Path(saved)
        if adapter.sparse or any(g.reference is not None for g in adapter.grids):
            raise ValueError("Cached selection currently supports persistent forecasts without a reference gate.")
        prior=cache.read(saved/"selection_summary.json")
    started=phase_start=perf_counter()
    timings={}
    def mark(name):
        nonlocal phase_start
        now=perf_counter()
        timings[name]=now-phase_start
        phase_start=now
    start0=data.index[0]
    cut=(start0+(data.index[-1]-start0)*p.discovery_fraction).normalize()
    start=cut+pd.Timedelta(days=p.block_days)
    summary=dict(training_start=stamp(start0),training_end=stamp(data.index[-1]),
                 discovery_exclusive_end=stamp(cut),confirmation_start=stamp(start),
                 embargo_days=p.block_days,coarse_significant=0,planned_refinement=0,
                 confirmation_significant=0,plateaus=0,representatives=0)
    def finish(status,bank=None,reps=(),frozen=None,features=None,reason=None):
        mark("finalize_or_stopped_phase")
        summary.update(status=status,reason=reason,timing_seconds={**timings,"total":perf_counter()-started})
        if prior is not None:
            cache.equal({k:v for k,v in prior.items() if k not in ("timing_seconds","selection_reused")},
                        {k:v for k,v in summary.items() if k!="timing_seconds"},"reconstructed fold summary")
            summary["selection_reused"]=True
        write_json(out/"selection_summary.json",summary)
        return SelectedFit(status,bank or {},tuple(reps),frozen or {},features or {},summary.copy())
    from .runtime import current
    rt=current()
    reuse=[]; disk_reuse=[]
    def memo_get(phase,extra=None):
        if shared_key is None or rt is None or not rt.share: return None
        value=rt.memo_get((shared_key,phase,extra))
        if value is not None:
            reuse.append(phase)
            summary["shared_computations_reused"]=list(reuse)
            if rt.memo_source=="checkpoint":
                disk_reuse.append(phase)
                summary["persistent_checkpoints_reused"]=list(disk_reuse)
                print(f"    Resuming completed checkpoint: {phase}",flush=True)
            else: print(f"    Reusing identical in-run {phase} calculation",flush=True)
        return value
    def memo_put(phase,value,size,extra=None):
        if shared_key is not None and rt is not None and rt.share:
            rt.memo_put((shared_key,phase,extra),value,size)
    horizon_plan=None
    calibration_start=None
    def restrict_track(gate,contrast):
        if horizon_plan is not None:
            allowed={(r,h) for r,hs in horizon_plan[contrast].items() for h in hs}
            gate=gate.copy()
            gate["significant_positive"] &= np.array([(r,h) in allowed for r,h in
                gate[["representation","future_window"]].itertuples(index=False,name=None)],dtype=bool)
        return gate
    if p.holding_time_horizons:
        from .holding_horizons import build_plan
        if prior is not None: raise ValueError("Adaptive horizons cannot reuse old selection.")
        calibration_start=(start0+(cut-start0)*p.calibration_fraction).normalize()
        calibration=data.iloc[:data.index.searchsorted(calibration_start)]
        summary["horizon_calibration_exclusive_end"]=stamp(calibration_start)
        summary["discovery_inference_start"]=stamp(calibration_start)
        if calibration.empty:
            return finish("INSUFFICIENT_HOLDING_HISTORY",reason="No horizon calibration data.")
        configs={f"0/{c}":v for c,v in coarse_configs(adapter.grids[0].study).items()}
        cached=memo_get("holding_time_calibration")
        if cached is None:
            cached=build_plan(adapter.strategy.study,calibration,configs,adapter.representations,
                              p.joint_refinement_contrasts,p.block_days)
            memo_put("holding_time_calibration",cached,len(repr(cached).encode())*2)
        records,horizon_plan,union,all_h,block,details=cached
        pd.DataFrame(records).to_csv(out/"holding_time_calibration.csv",index=False)
        plan_record=dict(calibration_exclusive_end=stamp(calibration_start),
            discovery_exclusive_end=stamp(cut),calibration_fraction=p.calibration_fraction,
            rule="quantiles of candidate Kaplan-Meier medians; p25/4, p25/2, p25, p50, p75, 2*p75, 4*p75; round half-up to whole candles, minimum one",
            minimum_completed_per_candidate=2,minimum_block_days=p.block_days,
            effective_block_days=block,by_track=details,
            joint_horizons={r:list(hs) for r,hs in union.items()})
        write_json(out/"horizon_plan.json",plan_record)
        summary["horizon_plan"]=plan_record
        print(f"    Holding-time calibration ends {stamp(calibration_start)} | block/embargo {block} days",flush=True)
        for contrast,by_rep in horizon_plan.items():
            for r,hs in by_rep.items():
                print(f"      {contrast} {r}: {', '.join(hs) or 'no identifiable horizon'}",flush=True)
        mark("holding_time_horizon_calibration")
        if not any(horizon_plan[p.required_contrasts[0]].values()):
            return finish("INSUFFICIENT_HOLDING_HISTORY",reason="No identifiable median of completed/censored holding durations for this track.")
        p=replace(p,horizons=all_h,block_days=block,holding_time_horizons=False)
        adapter=PanelAdapter(adapter.strategy,p,union)
        start=cut+pd.Timedelta(days=block)
        summary.update(confirmation_start=stamp(start),embargo_days=block)
        if cut-calibration_start<pd.Timedelta(days=2*block):
            return finish("INSUFFICIENT_HISTORY",reason="Discovery after horizon calibration cannot fit two effective blocks.")
    axes=[_validate_grid(g) for g in adapter.grids]
    if cut<=start0 or data.index[-1]-start<pd.Timedelta(days=2*p.block_days):
        return finish("INSUFFICIENT_HISTORY",reason="Cannot fit discovery, one-block embargo and two confirmation blocks.")
    coarse={}; coarse_local=[]; coarse_plan=[]
    for i,g in enumerate(adapter.grids):
        coords=coarse_configs(g.study); coarse_local.append(coords)
        for c,item in _entries(g,coords).items(): coarse[f"{i}/{c}"]=item
        coarse_plan.extend((r,f"{i}/{c}",h) for r in g.study.representations for c in coords
                           for h in (adapter.horizons_by_rep[r] if horizon_plan is not None else g.study.return_windows)
                           if adapter.allowed(r,coarse[f"{i}/{c}"]["value"]))
    write_json(out/"coarse_parameters.json",coarse)
    mark("grid_validation_and_coarse_plan")
    discovery=data.iloc[:data.index.searchsorted(cut)]
    cached_discovery=prior is not None and (saved/"discovery.csv").is_file()
    shared_discovery=None if cached_discovery else memo_get("discovery")
    if cached_discovery:
        import shutil
        cache.equal(cache.read(saved/"coarse_parameters.json"),coarse,"coarse parameters")
        frozen=cache.read(saved/"frozen_observation_plan.json")
        shutil.copyfile(saved/"sampling_ranking.csv",out/"sampling_ranking.csv")
        tested=cache.inference(saved,"discovery.csv",coarse_plan,p,prior,"discovery_family")
        reference=None
    elif shared_discovery is not None:
        # Panel freeze is metadata (including the current track's identity).
        frozen=adapter.freeze(discovery,out)
        tested=shared_discovery.copy(deep=True); reference=None
        mark("discovery_shared_computation")
    else:
        try:
            frozen=adapter.freeze(discovery,out)
            mark("discovery_sampling")
            if "evaluation_end" in frozen:
                discovery=discovery.loc[:pd.Timestamp(frozen["evaluation_end"])]
            panels,targets,refs=adapter.observations(discovery,frozen,coarse,start=calibration_start)
        except InsufficientHistory as exc:
            return finish("INSUFFICIENT_HISTORY",reason=str(exc))
        if rt is not None: rt.release_processes()
        mark("discovery_observations")
        tested=test_family(panels,targets,coarse_plan,p,sparse=adapter.sparse)
        reference=_reference_test(refs,targets,coarse,p,any(g.reference is not None for g in adapter.grids))
        if shared_key is not None and reference is None:
            memo_put("discovery",tested.copy(deep=True),int(tested.memory_usage(deep=True).sum()))
        # No discovery arrays needed once its tests are calculated. Free them
        # before allocating the significantly larger confirmation panel.
        del panels,targets,refs
        mark("discovery_inference_compute")
    write_json(out/"frozen_observation_plan.json",frozen)
    tested.to_csv(out/"discovery.csv",index=False)
    print(f"    Discovery: {tested.attrs.get('tested_comparisons',0):,}/{len(tested):,} testable comparisons",flush=True)
    if reference is not None: reference.to_csv(out/"discovery_reference.csv",index=False)
    seeds=_passed(tested,p,reference)
    if horizon_plan is not None:
        seeds=restrict_track(seeds,p.required_contrasts[0])
    summary["discovery_family"]=dict(tested.attrs); summary["coarse_significant"]=int(seeds.significant_positive.sum())
    if p.joint_refinement_contrasts: summary["track"]=p.required_contrasts[0]
    mark("discovery_inference")
    if not tested.status.eq("TESTED").any():
        return finish("INSUFFICIENT_OBSERVATIONS",reason="No testable discovery comparisons.")
    if not seeds.significant_positive.any():
        return finish("NO_DISCOVERY_SEEDS",reason="No eligible globally significant coarse seeds.")
    union_seeds=seeds
    if p.joint_refinement_contrasts:
        # Each direction qualifies independently, but confirmation adjusts over
        # the same frozen union of neighborhoods in both runs.
        gates=[restrict_track(_passed(tested,replace(p,required_contrasts=(c,)),reference),c)
               for c in p.joint_refinement_contrasts]
        keys=["representation","candidate_id","future_window"]
        union_seeds=pd.concat(gates).groupby(keys,sort=False).significant_positive.any().reset_index()
        summary["track"]=p.required_contrasts[0]
        summary["joint_coarse_seeds"]=int(union_seeds.significant_positive.sum())
    fine={}; local_banks=[]; plan=[]; track_plan=set()
    for i,g in enumerate(adapter.grids):
        local=union_seeds[union_seeds.candidate_id.str.startswith(f"{i}/")].copy()
        local["candidate_id"]=local.candidate_id.str.split("/",n=1).str[1]
        _,bank,planned=neighborhood_plan(g.study,g.refinement,local,coarse_local[i])
        local_banks.append(bank)
        own=seeds[seeds.candidate_id.str.startswith(f"{i}/")].copy()
        own["candidate_id"]=own.candidate_id.str.split("/",n=1).str[1]
        _,own_bank,own_plan=neighborhood_plan(g.study,g.refinement,own,coarse_local[i])
        lookup={tuple(v.items()):c for c,v in bank.items()}
        for (r,h),ids in own_plan.items():
            track_plan.update((r,f"{i}/{lookup[tuple(own_bank[c].items())]}",h) for c in ids)
        entries=_entries(g,bank)
        fine.update({f"{i}/{c}":item for c,item in entries.items()})
        for (r,h),ids in planned.items():
            plan.extend((r,f"{i}/{c}",h) for c in ids if adapter.allowed(r,entries[c]["value"]))
    if len(set(plan))!=len(plan): raise RuntimeError("Duplicated planned comparisons.")
    plan_df=pd.DataFrame([dict(representation=r,candidate_id=c,future_window=h,
                                  sweep=fine[c]["sweep"],**fine[c]["coordinates"]) for r,c,h in plan])
    plan_df.to_csv(out/"refinement_plan.csv",index=False)
    summary["planned_refinement"]=len(plan)
    if p.joint_refinement_contrasts:
        track_plan &= set(plan)
        summary["track_planned_refinement"]=len(track_plan)
        plan_df["eligible_for_track"]=[v in track_plan for v in plan]
        plan_df.to_csv(out/"refinement_plan.csv",index=False)
    print(f"    Refinement: {len(plan):,} frozen representation/parameter/horizon comparisons",flush=True)
    summary["new_parameter_tuples"]=sum(c not in coarse for c in fine)
    # Preserve all discovery warmup anchors; only frozen planned tuples enter confirmation family.
    bank={**coarse,**fine}
    write_json(out/"refinement_parameters.json",bank)
    mark("refinement_planning")
    cached_confirmation=prior is not None and (saved/"confirmation.csv").is_file()
    # Frozen exact family and parameter definitions, including order.
    import hashlib
    plan_key=hashlib.sha256(json.dumps([plan,bank],default=str).encode()).hexdigest() if shared_key is not None else None
    shared_confirmation=None if cached_confirmation else memo_get("confirmation",plan_key)
    if cached_confirmation:
        cache.table(saved,"refinement_plan.csv",plan_df)
        cache.equal(cache.read(saved/"refinement_parameters.json"),bank,"refinement parameters")
        confirmed=cache.inference(saved,"confirmation.csv",plan,p,prior,"confirmation_family")
        reference=None
    elif shared_confirmation is not None:
        confirmed=shared_confirmation.copy(deep=True); reference=None
        mark("confirmation_shared_computation")
    else:
        try:
            panels,targets,refs=adapter.observations(data,frozen,bank,start=start)
        except InsufficientHistory as exc:
            return finish("INSUFFICIENT_OBSERVATIONS",reason=str(exc))
        if rt is not None: rt.release_processes()
        mark("confirmation_observations")
        confirmed=test_family(panels,targets,plan,p,sparse=adapter.sparse)
        reference=_reference_test(refs,targets,bank,p,any(g.reference is not None for g in adapter.grids))
        if shared_key is not None and reference is None:
            memo_put("confirmation",confirmed.copy(deep=True),int(confirmed.memory_usage(deep=True).sum()),plan_key)
    confirmed.to_csv(out/"confirmation.csv",index=False)
    if reference is not None: reference.to_csv(out/"confirmation_reference.csv",index=False)
    passes=_passed(confirmed,p,reference)
    if p.joint_refinement_contrasts:
        passes["significant_positive"] &= np.array([v in track_plan for v in passes[["representation","candidate_id","future_window"]].itertuples(index=False,name=None)],dtype=bool)
    summary["confirmation_family"]=dict(confirmed.attrs)
    summary["confirmation_significant"]=int(passes.significant_positive.sum())
    print(f"    Confirmation: {summary['confirmation_significant']:,} passes from {len(confirmed):,} comparisons",flush=True)
    mark("confirmation_inference")
    if not confirmed.status.eq("TESTED").any():
        return finish("INSUFFICIENT_OBSERVATIONS",reason="No testable confirmation comparisons.")
    plates=[]
    for i,g in enumerate(adapter.grids):
        local=passes[passes.candidate_id.str.startswith(f"{i}/")].copy()
        local["candidate_id"]=local.candidate_id.str.split("/",n=1).str[1]
        q=refined_plateaus(local,g.study,g.refinement,axes[i],local_banks[i])
        q["candidate_id"]=f"{i}/"+q.candidate_id.astype(str)
        q["sweep"]=g.name; plates.append(q)
    plateaus=pd.concat(plates,ignore_index=True)
    plateaus.to_csv(out/"plateaus.csv",index=False)
    summary["plateaus"]=len(plateaus)
    mark("plateau_geometry")
    if cached_confirmation: cache.table(saved,"plateaus.csv",plateaus)
    if plateaus.empty: return finish("NO_CONFIRMED_PLATEAU",reason="No full-width significant fine-grid region.")
    # Completed grouping, like completed inference, is deterministic under the
    # verified source manifest. Continuous-panel execution needs only the IDs.
    # This route is private to validated fold resumption, not a bypass for
    # persistent adapters that need their original selection features.
    if grouping_source is not None and isinstance(adapter,PanelAdapter):
        from .selection_reuse import recover_panel_grouping
        recovered=recover_panel_grouping(grouping_source,summary,frozen,bank,tested,confirmed,
                                         plan_df,plateaus,p)
        if recovered is not None:
            members,corr,hashes=recovered
            members.to_csv(out/"signal_groups.csv",index=False);corr.to_csv(out/"signal_correlations.csv")
            reps=tuple(members.loc[members.representative.eq(True),["representation","candidate_id"]].itertuples(index=False,name=None))
            summary["representatives"]=len(reps)
            summary["selected_signals"]=[{"representation":r,"candidate_id":c,**bank[c]} for r,c in reps]
            summary["grouping_reused"]={"source":str(grouping_source),"sha256":hashes}
            write_json(out/"selected_parameters.json",summary["selected_signals"])
            print(f"    Recovered completed correlation grouping: {len(reps)} representatives",flush=True)
            mark("correlation_grouping_recovery")
            return finish("CONFIRMED_PLATEAUS",bank,reps,frozen)
    # Only eligible confirmation forecast/target intersections enter the correlation.
    if cached_confirmation:
        panels,targets,refs=cache.reconstruct(adapter,data,frozen,bank,start,plateaus,confirmed)
    if shared_confirmation is not None:
        # For a panel provider use a projection of the original observation
        # family. Never shrink the full lookback/target eligibility mask.
        if isinstance(adapter,PanelAdapter):
            projection={r:list(dict.fromkeys(g.candidate_id)) for r,g in plateaus.groupby("representation")}
            print(f"    Rebuilding only {sum(map(len,projection.values()))} plateau columns across {len(projection)} representations",flush=True)
            panels,targets,refs=adapter.observations(data,frozen,bank,start=start,projection=projection)
        else:
            panels,targets,refs=adapter.observations(data,frozen,bank,start=start)
        if rt is not None: rt.release_processes()
        mark("confirmation_observation_reconstruction")
    print("    Calculating plateau correlations and grouping",flush=True)
    corr_panels={}
    for r,g in plateaus.groupby("representation"):
        ids=list(dict.fromkeys(g.candidate_id))
        valid=targets[r][list(dict.fromkeys(g.future_window))].notna().all(axis=1)
        features=panels[r].loc[valid,ids]
        if p.joint_refinement_contrasts:
            # Cluster only the actual traded side, leaving missing scores missing.
            features=features.clip(lower=0) if p.required_contrasts==("bullish_vs_zero",) else -features.clip(upper=0)
        corr_panels[r]=SignalPanel(features)
    members,corr=redundancy_filter(plateaus,corr_panels,p.correlation_threshold)
    if cached_confirmation:
        cache.table(saved,"signal_groups.csv",members)
        pd.testing.assert_frame_equal(pd.read_csv(saved/"signal_correlations.csv",index_col=0),corr,check_names=False,check_dtype=False,rtol=1e-10,atol=1e-12)
    members.to_csv(out/"signal_groups.csv",index=False); corr.to_csv(out/"signal_correlations.csv")
    reps=tuple(members.loc[members.representative.eq(True),["representation","candidate_id"]].itertuples(index=False,name=None))
    if not set(reps)<=set(zip(plateaus.representation,plateaus.candidate_id)):
        raise RuntimeError("Non-confirmed representative.")
    summary["representatives"]=len(reps)
    summary["selected_signals"]=[{"representation":r,"candidate_id":c,**bank[c]} for r,c in reps]
    write_json(out/"selected_parameters.json",summary["selected_signals"])
    mark("correlation_grouping")
    return finish("CONFIRMED_PLATEAUS",bank,reps,frozen,{r:v.signals for r,v in corr_panels.items()})
