"""Shared coarse-to-fine planning and plateau geometry."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import math
import numpy as np
import pandas as pd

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
