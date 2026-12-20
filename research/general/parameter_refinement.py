"""Strategy-independent coarse-to-fine directional predictive study.

Discovery chooses regions; later development data confirm a frozen family.
The existing daily block bootstrap and max-statistic are reused, in chunks
with identical calendar bounds and random draws. No holdout selection.

Supply a StudySpec and one AxisRefinement per numeric parameter axis.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from .signal_study import (
    SignalPanel, directional_tests, forward_returns, redundancy_filter,
    grid_selection,
)


@dataclass(frozen=True)
class AxisRefinement:
    # Five subdivisions = four new interior values, as in Donchian.
    subdivisions: int = 5
    scale: str = "linear"
    integer: bool = False
    allowed_values: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.subdivisions, int) or self.subdivisions < 2:
            raise ValueError("Need at least two subdivisions.")
        if self.scale not in ("linear", "log"):
            raise ValueError("Use linear or log coordinates.")
        if self.allowed_values is not None:
            v = np.asarray(self.allowed_values, dtype=float)
            if not len(v) or not np.isfinite(v).all() or not (np.diff(v)>0).all():
                raise ValueError("Allowed values must be finite, ordered, unique.")


@dataclass(frozen=True)
class RefinementSpec:
    axes: dict[str, AxisRefinement]
    discovery_fraction: float = 2/3
    # None means one full resampling block, not zero embargo.
    embargo_days: int | None = None
    batch_size: int = 256

    def __post_init__(self):
        if not 0 < self.discovery_fraction < 1:
            raise ValueError("Discovery fraction must be in (0,1).")
        if self.embargo_days is not None and self.embargo_days < 0:
            raise ValueError("Embargo cannot be negative.")
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("Batch size must be positive.")


def refined_axis(coarse, rule):
    """Fixed one-level interpolation. Preserve all coarse values; no extrapolation."""
    c = np.asarray(coarse, dtype=float)
    if len(c)<2 or not np.isfinite(c).all() or not (np.diff(c)>0).all():
        raise ValueError("Coarse axis must be strictly increasing.")
    if rule.scale == "log" and c[0] <= 0:
        raise ValueError("Log axis requires positive values.")
    if rule.integer and not np.equal(c, np.floor(c)).all():
        raise ValueError("Noninteger coarse value on integer axis.")
    allowed = None if rule.allowed_values is None else np.asarray(rule.allowed_values, float)
    if allowed is not None and not np.isin(c, allowed).all():
        raise ValueError("Coarse parameters must be allowed.")
    values = list(c)
    for a,b in zip(c,c[1:]):
        z = (np.geomspace(a,b,rule.subdivisions+1) if rule.scale=="log"
             else np.linspace(a,b,rule.subdivisions+1))
        for x in z[1:-1]:
            if allowed is not None:
                permitted = allowed[(allowed>a)&(allowed<b)]
                if not len(permitted):
                    continue
                coord = np.log if rule.scale=="log" else lambda u:u
                x = permitted[np.argmin(np.abs(coord(permitted)-coord(x)))]
            elif rule.integer:
                x = math.floor(x+.5)
            else:
                x = round(float(x),12)
            if a<x<b:
                values.append(x)
    out = sorted(set(values))
    if rule.integer:
        if not np.equal(out,np.floor(out)).all():
            raise ValueError("Allowed values violate integer axis.")
        return tuple(int(v) for v in out)
    return tuple(float(v) for v in out)


def full_axes(study, refinement):
    if set(study.axes) != set(refinement.axes):
        raise ValueError("Declare the refinement rule for every strategy axis.")
    return {k:refined_axis(v,refinement.axes[k]) for k,v in study.axes.items()}


def coarse_configs(study):
    return {f"p{i:03d}":dict(zip(study.axes,v))
            for i,v in enumerate(product(*study.axes.values()))}


def neighborhood_plan(study, refinement, discovery, configs):
    """Union of all +/- one coarse-cell boxes, separately for rep and horizon.

    Include the seed, failed coarse neighbors, and every allowed interpolated
    combination within the box; do not extend outside original bounds.
    """
    axes = full_axes(study,refinement)
    names = list(axes)
    seeds = discovery.loc[discovery.significant_positive].copy()
    selected = {}
    for row in seeds.itertuples(index=False):
        if row.representation not in study.representations or row.future_window not in study.return_windows:
            raise ValueError("Unexpected discovery context.")
        point = configs[row.candidate_id]
        ranges = []
        for name in names:
            coarse = list(study.axes[name])
            j = coarse.index(point[name])
            a,b = coarse[max(0,j-1)],coarse[min(len(coarse)-1,j+1)]
            ranges.append([x for x in axes[name] if a<=x<=b])
        key = (row.representation,row.future_window)
        selected.setdefault(key,set()).update(product(*ranges))
    all_points = sorted(set().union(*selected.values())) if selected else []
    # Reuse IDs for original coarse values so provider can include warmup
    # anchors without evaluating identical parameters twice.
    old_ids = {tuple(c[k] for k in names):cid for cid,c in configs.items()}
    new_ids = {v:old_ids[v] if v in old_ids else f"r{i:06d}"
               for i,v in enumerate(all_points)}
    bank = {new_ids[v]:dict(zip(names,v)) for v in all_points}
    plan = {(r,h):tuple(new_ids[v] for v in sorted(s)) for (r,h),s in sorted(selected.items())}
    return axes,bank,plan


def scaled_coordinates(coarse, fine, rule):
    """Measure width in units of original intervals, with the chosen spacing law."""
    c = np.asarray(coarse,float); f = np.asarray(fine,float)
    if rule.scale=="log":
        c,f=np.log(c),np.log(f)
    return np.interp(f,c,np.arange(len(c),dtype=float))


def maximal_refined_boxes(mask, coordinates, minimum_widths, min_points=3):
    """Maximal fully passing axis-aligned boxes; untested values are false.

    Enumerate endpoint ranges on all axes but the final one; find contiguous
    true runs on the final axis. A box is maximal iff it cannot grow by one
    grid position along any side. Avoid enumerating every possible N-D box.
    """
    m = np.asarray(mask,dtype=bool)
    if m.ndim<1 or len(coordinates)!=m.ndim or len(minimum_widths)!=m.ndim:
        raise ValueError("Invalid rectangular-grid coordinates.")
    if not m.any():
        return []
    def wide(axis,a,b):
        return (b-a+1>=min_points and
                coordinates[axis][b]-coordinates[axis][a]>=minimum_widths[axis]-1e-10)
    # Restrict enumeration to the bounding box of passing cells.
    idx = np.nonzero(m)
    limits = [(int(v.min()),int(v.max())) for v in idx]
    intervals = [[(a,b) for a in range(lo,hi+1)
                  for b in range(a+min_points-1,hi+1) if wide(j,a,b)]
                 for j,(lo,hi) in enumerate(limits[:-1])]
    if any(not v for v in intervals):
        return []
    boxes = []
    for head in product(*intervals):
        sl = tuple(slice(a,b+1) for a,b in head)
        tail = m[sl+(slice(None),)]
        if m.ndim>1:
            tail = tail.all(axis=tuple(range(m.ndim-1)))
        edges = np.flatnonzero(np.diff(np.r_[False,tail,False]))
        for a,b_excl in zip(edges[::2],edges[1::2]):
            a,b=int(a),int(b_excl-1)
            if not wide(m.ndim-1,a,b):
                continue
            box=(*head,(a,b))
            grow=False
            for j,(lo,hi) in enumerate(box[:-1]):
                for edge in (lo-1,hi+1):
                    if edge<0 or edge>=m.shape[j]:
                        continue
                    test=[slice(p,q+1) for p,q in box]
                    test[j]=slice(edge,edge+1)
                    if m[tuple(test)].all():
                        grow=True
                        break
                if grow:
                    break
            if not grow:
                boxes.append(box)
    return boxes


def refined_plateaus(results, study, refinement, axes, bank):
    names=list(axes)
    shape=tuple(len(axes[k]) for k in names)
    lookup={k:{v:i for i,v in enumerate(axes[k])} for k in names}
    ids={tuple(c[k] for k in names):cid for cid,c in bank.items()}
    coords=[scaled_coordinates(study.axes[k],axes[k],refinement.axes[k]) for k in names]
    widths=[(study.min_plateau-1)/refinement.axes[k].subdivisions for k in names]
    rows=[]
    for (r,h),group in results.groupby(["representation","future_window"],sort=True):
        mask=np.zeros(shape,dtype=bool)
        for cid in group.loc[group.significant_positive,"candidate_id"]:
            c=bank[cid]
            mask[tuple(lookup[k][c[k]] for k in names)]=True
        for box in maximal_refined_boxes(mask,coords,widths,study.min_plateau):
            row=dict(representation=r,future_window=h,
                     passing_grid_points=int(np.prod([b-a+1 for a,b in box])))
            chosen=[]
            for j,(k,(a,b)) in enumerate(zip(names,box)):
                values=axes[k]
                mid=(values[a]+values[b])/2
                i=min(range(a,b+1),key=lambda q:(abs(values[q]-mid),-values[q]))
                chosen.append(values[i])
                row.update({k+"_first":values[a],k+"_last":values[b],
                            k+"_selected":values[i],k+"_width_coarse_intervals":
                                float(coords[j][b]-coords[j][a])})
            row["candidate_id"]=ids[tuple(chosen)]
            rows.append(row)
    cols=["representation","future_window","passing_grid_points"]+[
        k+s for k in names for s in ("_first","_last","_selected","_width_coarse_intervals")
    ]+["candidate_id"]
    return pd.DataFrame(rows,columns=cols)


def window_panel(panel, start=None):
    if start is None:
        return panel
    keep=panel.signals.index>=start
    return SignalPanel(panel.signals.loc[keep], None if panel.target_deadline is None
                       else panel.target_deadline[keep])


def study_kwargs(spec):
    return dict(block_days=spec.block_days,n_boot=spec.n_boot,seed=spec.seed,
                alpha=spec.alpha,min_direction_observations=spec.min_direction_observations)


def attach_parameters(results,bank,names):
    for k in names:
        results[k]=results.candidate_id.map(lambda cid:bank[cid][k])
    return results


def discovery_screen(minute,study,configs):
    panels={}; targets={}
    for r in study.representations:
        p=study.observe(minute,r,configs)
        if list(p.signals.columns)!=list(configs):
            raise ValueError("Provider changed coarse candidate grid.")
        panels[r]=p
        targets[r]=forward_returns(minute.close,p.signals.index,study.return_windows,p.target_deadline)
        print(f"  discovery {r}: {len(p.signals):,} observations",flush=True)
    tested=directional_tests(panels,targets,**study_kwargs(study))
    return attach_parameters(tested,configs,study.axes)


def combine_null_max(tables, maxima, study):
    """Reconstruct the same global maxT correction as a monolithic test."""
    all_results=pd.concat(tables,ignore_index=True)
    all_results["adjusted_p"]=np.nan
    all_results["significant_positive"]=False
    ok=all_results.status.eq("TESTED")
    family_p=None
    valid=[m for m in maxima if m is not None]
    if ok.any():
        if not valid:
            raise ValueError("Missing bootstrap maximum for testable candidates.")
        global_max=np.maximum.reduce(valid)
        if len(global_max)!=study.n_boot or not np.isfinite(global_max).all():
            raise ValueError("Invalid joint bootstrap maxima.")
        observed=all_results.loc[ok,"statistic"].to_numpy()
        ordered=np.sort(global_max)
        p=(1+study.n_boot-np.searchsorted(ordered,observed,side="left"))/(study.n_boot+1)
        all_results.loc[ok,"adjusted_p"]=p
        all_results.loc[ok,"significant_positive"]=(observed>0)&(p<study.alpha)
        family_p=float((1+np.count_nonzero(global_max>=observed.max()))/(study.n_boot+1))
    all_results.attrs.update(planned_comparisons=len(all_results),
                             tested_comparisons=int(ok.sum()),family_p=family_p)
    return all_results


def confirmation_screen(minute,study,refinement,coarse,bank,plan,start):
    tables=[]; maxima=[]; clocks={}
    bounds=(start.normalize(),minute.index[-1].normalize())
    # All batches use identical UTC day boundaries and RNG draws. Raw scores
    # are not compared on a locally smaller family.
    for r in study.representations:
        windows={h:set(plan[(r,h)]) for h in study.return_windows if (r,h) in plan}
        if not windows:
            continue
        union=sorted(set().union(*windows.values()))
        print(f"  confirmation {r}: {len(union):,} unique planned settings; "
              f"{sum(map(len,windows.values())):,} comparisons",flush=True)
        reference_index=None; reference_deadline=None; target=None
        for offset in range(0,len(union),refinement.batch_size):
            ids=union[offset:offset+refinement.batch_size]
            # Coarse grid anchors keep original warmup constraints in every
            # batch. They are NOT automatically part of the hypothesis family.
            configs={**coarse,**{cid:bank[cid] for cid in ids}}
            p=window_panel(study.observe(minute,r,configs),start)
            if list(p.signals.columns)!=list(configs):
                raise ValueError("Provider changed confirmation candidate grid.")
            if not len(p.signals):
                raise ValueError(f"No confirmation observations for {r}.")
            if reference_index is None:
                reference_index=p.signals.index.copy()
                reference_deadline=p.target_deadline
                clocks[r]=reference_index
                target=forward_returns(minute.close,reference_index,list(windows),reference_deadline)
                print(f"    {len(reference_index):,} eligible confirmation observations",flush=True)
            elif (not p.signals.index.equals(reference_index) or
                  (reference_deadline is None)!=(p.target_deadline is None) or
                  (reference_deadline is not None and not reference_deadline.equals(p.target_deadline))):
                raise ValueError("Provider changed common observation sample between batches. "
                                 "Supply fixed warmup/eligibility inputs; do not compare changing samples.")
            # Test only the discovery-defined representation/horizon pairs;
            # other coarse columns are present solely for common eligibility.
            for h,wanted in windows.items():
                use=[c for c in ids if c in wanted]
                if not use:
                    continue
                panel=SignalPanel(p.signals[use],p.target_deadline)
                out=directional_tests({r:panel},{r:target[[h]]},
                                      **study_kwargs(study),calendar_bounds=bounds,
                                      return_null_max=True)
                maxima.append(out.attrs.pop("null_max"))
                out.attrs.clear()
                tables.append(out)
            print(f"    {min(offset+len(ids),len(union)):,}/{len(union):,} settings",flush=True)
    return attach_parameters(combine_null_max(tables,maxima,study),bank,study.axes),clocks


def selected_groups(minute,study,coarse,bank,plateaus,start,clocks):
    panels={}
    for r,group in plateaus.groupby("representation",sort=True):
        ids=list(dict.fromkeys(group.candidate_id))
        p=window_panel(study.observe(minute,r,{**coarse,**{c:bank[c] for c in ids}}),start)
        # Match the confirmation observation clock exactly. Do not let a
        # smaller representative bank introduce new correlations.
        clock=clocks[r]
        if (p.signals.index.get_indexer(clock)<0).any():
            raise ValueError("Selected forecasts cannot reproduce the confirmation clock.")
        panels[r]=SignalPanel(p.signals.loc[clock,ids])
    return redundancy_filter(plateaus,panels,study.correlation_threshold)


def run_refined_study(minute,study,refinement,*,output_dir="results",metadata=None):
    """Run on a supplied TRAINING PREFIX. Can be called inside a walk-forward fit."""
    if len(minute)<2 or minute.index.tz is None or not minute.index.is_monotonic_increasing:
        raise ValueError("Supply unique chronological UTC minute observations.")
    if minute.index.has_duplicates:
        raise ValueError("Duplicate training observations.")
    cut=(minute.index[0]+(minute.index[-1]-minute.index[0])*refinement.discovery_fraction).normalize()
    embargo=study.block_days if refinement.embargo_days is None else refinement.embargo_days
    start=cut+pd.Timedelta(days=embargo)
    if cut<=minute.index[0] or minute.index[-1]-start<pd.Timedelta(days=2*study.block_days):
        raise ValueError("Insufficient history for chronological discovery and confirmation.")
    coarse=coarse_configs(study)
    # Validate expansion even when no seed passes.
    full_axes(study,refinement)
    out=Path(output_dir)/(study.name+"_refined_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    print(f"Discovery before {cut} | embargo {embargo} days | "
          f"confirmation from {start} through {minute.index[-1]}",flush=True)
    discovery=discovery_screen(minute.loc[minute.index<cut],study,coarse)
    disc_stats=dict(discovery.attrs)
    discovery.to_csv(out/"discovery.csv",index=False)
    discovery_plateaus=grid_selection(discovery,study,coarse)
    discovery_plateaus.to_csv(out/"discovery_plateaus.csv",index=False)
    axes,bank,plan=neighborhood_plan(study,refinement,discovery,coarse)
    plan_rows=[dict(representation=r,future_window=h,candidate_id=c,
                    original_coarse=c in coarse,**bank[c])
               for (r,h),ids in plan.items() for c in ids]
    planned=pd.DataFrame(plan_rows,columns=["representation","future_window","candidate_id",
                                           "original_coarse",*study.axes])
    planned.to_csv(out/"refinement_plan.csv",index=False)
    print(f"Discovery passes: {int(discovery.significant_positive.sum())} | "
          f"planned refinement comparisons: {len(planned):,} | "
          f"new parameter tuples: {sum(c not in coarse for c in bank):,}",flush=True)
    if plan:
        tests,clocks=confirmation_screen(minute,study,refinement,coarse,bank,plan,start)
        if len(tests)!=len(planned) or tests.duplicated(
                ["representation","future_window","candidate_id"]).any():
            raise ValueError("Confirmation did not match frozen refinement plan.")
        actual=set(zip(tests.representation,tests.future_window,tests.candidate_id))
        expected=set(zip(planned.representation,planned.future_window,planned.candidate_id))
        if actual!=expected:
            raise ValueError("Confirmation family differs from plan.")
        stats=dict(tests.attrs)
        plateaus=refined_plateaus(tests,study,refinement,axes,bank)
        members,corr=selected_groups(minute,study,coarse,bank,plateaus,start,clocks)
    else:
        tests=pd.DataFrame(columns=list(discovery.columns))
        stats=dict(planned_comparisons=0,tested_comparisons=0,family_p=None)
        plateaus=refined_plateaus(tests,study,refinement,axes,bank)
        members,corr=redundancy_filter(plateaus,{},study.correlation_threshold)
    tests.to_csv(out/"confirmation.csv",index=False)
    plateaus.to_csv(out/"plateaus.csv",index=False)
    members.to_csv(out/"signal_groups.csv",index=False)
    corr.to_csv(out/"signal_correlations.csv")
    pd.DataFrame.from_dict(bank,orient="index").rename_axis("candidate_id").to_csv(out/"parameters.csv")
    summary=dict(
        study=study.name,
        training_start=str(minute.index[0]),training_end=str(minute.index[-1]),
        discovery_exclusive_end=str(cut),confirmation_start=str(start),embargo_calendar_days=embargo,
        discovery_fraction=refinement.discovery_fraction,discovery_statistics=disc_stats,
        discovery_significant=int(discovery.significant_positive.sum()),
        refinement_axes={k:asdict(v) for k,v in refinement.axes.items()},
        coarse_axes=study.axes,expanded_axes=axes,
        min_plateau_points=study.min_plateau,
        min_width_coarse_intervals={k:(study.min_plateau-1)/v.subdivisions
                                    for k,v in refinement.axes.items()},
        planned_refinement_comparisons=len(planned),
        confirmation_statistics=stats,
        confirmation_significant=int(tests.significant_positive.sum()),
        plateaus=len(plateaus),representatives=int(members.representative.eq(True).sum()),
        status=("NO_DISCOVERY_SEEDS" if not plan else
                "NO_CONFIRMED_PLATEAU" if plateaus.empty else "CONFIRMED_PLATEAUS"),
        n_boot=study.n_boot,seed=study.seed,alpha=study.alpha,block_days=study.block_days,
        return_windows=study.return_windows,
        holdout_analysed=False,
        inference_note=("Chronological development confirmation with one-block embargo; "
                        "not independent proof of market stability, especially when development "
                        "results have already been inspected. No repeated refinement rounds."),
        metadata=metadata or {},
    )
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"Confirmation passes: {summary['confirmation_significant']} | "
          f"plateaus: {len(plateaus)} | representatives: {summary['representatives']}",flush=True)
    print("Results:",out.resolve(),flush=True)
    return out,discovery,tests,plateaus,axes
