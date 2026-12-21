"""One mandatory discovery -> refinement -> confirmation -> grouping gate.

Both persistent and session observation adapters implement the same contract.
The engine controls the split, planning, inference, and selection, never an
individual strategy. No coarse-screen result can become a SelectedFit.
"""
from dataclasses import dataclass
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

def make_adapter(strategy,protocol):
    if isinstance(strategy,StrategySpec): return PersistentAdapter(strategy,protocol)
    if isinstance(strategy,SessionStrategy): return SessionAdapter(strategy,protocol)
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
    t=test_family(refpanels,targets,plan,replace(p,contrasts=("directional",),required_contrasts=("directional",)))
    by={(r,c,h):row for (r,c,h),row in zip(t[["representation","candidate_id","future_window"]].itertuples(index=False,name=None),t.to_dict("records"))}
    return pd.DataFrame([{**by[(r,v,h)],"candidate_id":c} for (r,c),v in mapping.items() for h in p.horizons])

def select_fit(data,adapter,protocol,out):
    """Only supplied prefix; no evaluation or holdout argument exists."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    p=protocol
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
        write_json(out/"selection_summary.json",summary)
        return SelectedFit(status,bank or {},tuple(reps),frozen or {},features or {},summary.copy())
    axes=[_validate_grid(g) for g in adapter.grids]
    if cut<=start0 or data.index[-1]-start<pd.Timedelta(days=2*p.block_days):
        return finish("INSUFFICIENT_HISTORY",reason="Cannot fit discovery, one-block embargo and two confirmation blocks.")
    coarse={}; coarse_local=[]; coarse_plan=[]
    for i,g in enumerate(adapter.grids):
        coords=coarse_configs(g.study); coarse_local.append(coords)
        for c,item in _entries(g,coords).items(): coarse[f"{i}/{c}"]=item
        coarse_plan.extend((r,f"{i}/{c}",h) for r in g.study.representations for c in coords
                           for h in g.study.return_windows if adapter.allowed(r,coarse[f"{i}/{c}"]["value"]))
    write_json(out/"coarse_parameters.json",coarse)
    mark("grid_validation_and_coarse_plan")
    discovery=data.loc[data.index<cut]
    try:
        frozen=adapter.freeze(discovery,out)
        mark("discovery_sampling")
        if "evaluation_end" in frozen:
            discovery=discovery.loc[:pd.Timestamp(frozen["evaluation_end"])]
        panels,targets,refs=adapter.observations(discovery,frozen,coarse)
    except InsufficientHistory as exc:
        return finish("INSUFFICIENT_HISTORY",reason=str(exc))
    write_json(out/"frozen_observation_plan.json",frozen)
    mark("discovery_observations")
    tested=test_family(panels,targets,coarse_plan,p,sparse=adapter.sparse)
    tested.to_csv(out/"discovery.csv",index=False)
    print(f"    Discovery: {tested.attrs.get('tested_comparisons',0):,}/{len(tested):,} testable comparisons",flush=True)
    reference=_reference_test(refs,targets,coarse,p,any(g.reference is not None for g in adapter.grids))
    if reference is not None: reference.to_csv(out/"discovery_reference.csv",index=False)
    seeds=_passed(tested,p,reference)
    summary["discovery_family"]=dict(tested.attrs); summary["coarse_significant"]=int(seeds.significant_positive.sum())
    mark("discovery_inference")
    if not tested.status.eq("TESTED").any():
        return finish("INSUFFICIENT_OBSERVATIONS",reason="No testable discovery comparisons.")
    if not seeds.significant_positive.any():
        return finish("NO_DISCOVERY_SEEDS",reason="No eligible globally significant coarse seeds.")
    fine={}; local_banks=[]; plan=[]
    for i,g in enumerate(adapter.grids):
        local=seeds[seeds.candidate_id.str.startswith(f"{i}/")].copy()
        local["candidate_id"]=local.candidate_id.str.split("/",n=1).str[1]
        _,bank,planned=neighborhood_plan(g.study,g.refinement,local,coarse_local[i])
        local_banks.append(bank)
        entries=_entries(g,bank)
        fine.update({f"{i}/{c}":item for c,item in entries.items()})
        for (r,h),ids in planned.items():
            plan.extend((r,f"{i}/{c}",h) for c in ids if adapter.allowed(r,entries[c]["value"]))
    if len(set(plan))!=len(plan): raise RuntimeError("Duplicated planned comparisons.")
    plan_df=pd.DataFrame([dict(representation=r,candidate_id=c,future_window=h,
                                  sweep=fine[c]["sweep"],**fine[c]["coordinates"]) for r,c,h in plan])
    plan_df.to_csv(out/"refinement_plan.csv",index=False)
    summary["planned_refinement"]=len(plan)
    print(f"    Refinement: {len(plan):,} frozen representation/parameter/horizon comparisons",flush=True)
    summary["new_parameter_tuples"]=sum(c not in coarse for c in fine)
    # Preserve all discovery warmup anchors; only frozen planned tuples enter confirmation family.
    bank={**coarse,**fine}
    write_json(out/"refinement_parameters.json",bank)
    mark("refinement_planning")
    try:
        panels,targets,refs=adapter.observations(data,frozen,bank,start=start)
    except InsufficientHistory as exc:
        return finish("INSUFFICIENT_OBSERVATIONS",reason=str(exc))
    mark("confirmation_observations")
    confirmed=test_family(panels,targets,plan,p,sparse=adapter.sparse)
    confirmed.to_csv(out/"confirmation.csv",index=False)
    reference=_reference_test(refs,targets,bank,p,any(g.reference is not None for g in adapter.grids))
    if reference is not None: reference.to_csv(out/"confirmation_reference.csv",index=False)
    passes=_passed(confirmed,p,reference)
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
    if plateaus.empty: return finish("NO_CONFIRMED_PLATEAU",reason="No full-width significant fine-grid region.")
    # Only eligible confirmation forecast/target intersections enter the correlation.
    corr_panels={}
    for r,g in plateaus.groupby("representation"):
        ids=list(dict.fromkeys(g.candidate_id))
        valid=targets[r][list(dict.fromkeys(g.future_window))].notna().all(axis=1)
        corr_panels[r]=SignalPanel(panels[r].loc[valid,ids])
    members,corr=redundancy_filter(plateaus,corr_panels,p.correlation_threshold)
    members.to_csv(out/"signal_groups.csv",index=False); corr.to_csv(out/"signal_correlations.csv")
    reps=tuple(members.loc[members.representative.eq(True),["representation","candidate_id"]].itertuples(index=False,name=None))
    if not set(reps)<=set(zip(plateaus.representation,plateaus.candidate_id)):
        raise RuntimeError("Non-confirmed representative.")
    summary["representatives"]=len(reps)
    summary["selected_signals"]=[{"representation":r,"candidate_id":c,**bank[c]} for r,c in reps]
    write_json(out/"selected_parameters.json",summary["selected_signals"])
    mark("correlation_grouping")
    return finish("CONFIRMED_PLATEAUS",bank,reps,frozen,{r:v.signals for r,v in corr_panels.items()})
