"""Current persistent spot portfolio weight fitting."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import math
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
from .weight_validation import pbo_from_stats, PBO_BLOCKS

def _write_json(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

WINDOW_DAYS=234
GRID_MAX=5151
GRID_DIVISIONS_MAX=100
DAY_NS=86_400_000_000_000
VERSION="weights-2"


def _calibration_execution(execution):
    """Fit at unlevered targets; leverage must not change the weight choice."""
    return replace(execution,exposure_multiplier=1.,long_borrow_apr=None,
                   maintenance_margin=execution.maintenance_margin
                   if execution.position=="long_short" else None)


def _grid(n):
    """Nonnegative weights summing to one, bounded enumerated simplex grid."""
    if n<2 or n>GRID_MAX:
        return None,None
    divisions=next((d for d in range(GRID_DIVISIONS_MAX,0,-1)
                    if math.comb(d+n-1,n-1)<=GRID_MAX),None)
    if divisions is None:
        return None,None
    if divisions==1:
        return np.eye(n,dtype=float),1
    # General compositions: no strategy assumptions. The cap bounds rows.
    def gen(total,count,prefix):
        if count==1:
            yield prefix+[total]
        else:
            for i in range(total+1):
                yield from gen(total-i,count-1,prefix+[i])
    # For very large n the only affordable grid generally has d=1.
    # Avoid recursion depth issues by using combinations of nonzero slots.
    if n>=100:
        from itertools import combinations_with_replacement
        rows=np.zeros((math.comb(divisions+n-1,n-1),n),dtype=float)
        for k,indices in enumerate(combinations_with_replacement(range(n),divisions)):
            for i in indices:
                rows[k,i]+=1./divisions
        return rows,divisions
    return np.asarray(list(gen(divisions,n,[])),dtype=float)/divisions,divisions


def _fit(configs,fit_dir,execution,exe, *, prepared_override, real_times=None, annualization=365.):
    """Fit each past window; average its winners, with equal-weight fallback."""
    n=len(configs)
    equal=np.full(n,1./n) if n else np.empty(0)
    record=fit_dir/"weights.json"
    if record.is_file():
        saved=json.loads(record.read_text())
        if saved["configs"]!=[list(x) for x in configs]:
            raise RuntimeError("Cached weight identities changed.")
        w=np.asarray(saved["weights"],dtype=float)
        if w.shape!=(n,) or not np.isfinite(w).all() or (w<0).any() or (n and not np.isclose(w.sum(),1)):
            raise RuntimeError("Invalid cached weights.")
        return w,saved
    fit_dir.mkdir(parents=True,exist_ok=True)
    def finish(w,status,**kw):
        kw.setdefault("pbo",dict(status="NOT_TESTABLE",reason=status,pbo=None))
        result=dict(configs=[list(x) for x in configs],weights=w.tolist(),status=status,**kw)
        _write_json(record,result)
        return w,result
    if n<2:
        return finish(equal,"FEWER_THAN_TWO_SIGNALS")
    prepared=prepared_override
    if prepared is None:
        return finish(equal,"INSUFFICIENT_COMPLETE_TRAINING_DAYS")
    grid,divisions=_grid(n)
    if grid is None:
        return finish(equal,"GRID_CAP_EXCEEDED")
    if not exe.is_file():
        if shutil.which("g++") is None:
            raise RuntimeError("Weight training requires g++; in WSL: sudo apt install g++")
        subprocess.run(["g++","-O3","-std=c++17","-fopenmp",
                        str(Path(__file__).with_name("_general_weight_search.cpp")),
                        "-o",str(exe)],check=True)
    times,prices,scores,start,nd=prepared
    if execution.position=="long_cash":
        np.maximum(scores,0.,out=scores)
    # Unique score vectors yield a compact lookup for ordinary binary
    # forecasts; continuous score functions work without special casing.
    patterns,code=np.unique(scores,axis=0,return_inverse=True)
    del scores
    gross=np.r_[1.,prices[1:]/prices[:-1]]
    elapsed=np.r_[0,np.diff((times if real_times is None else real_times).asi8)]/float(365*DAY_NS)
    day=(times.asi8-start.value-1)//DAY_NS
    with tempfile.TemporaryDirectory(prefix="general_weight_fit_") as tmp:
        tmp=Path(tmp); binary=tmp/"input.bin"; output=tmp/"windows.csv"
        pbo_path=tmp/"pbo.bin"
        with binary.open("wb") as file:
            np.asarray([len(gross),nd,n,len(patterns),len(grid)],dtype="<i8").tofile(file)
            for a,dtype in ((gross,"<f8"),(elapsed,"<f8"),(day,"<i4"),(code,"<i4"),
                            (patterns,"<f8"),(grid,"<f8")):
                np.asarray(a,dtype=dtype).tofile(file)
        subprocess.run([str(exe.resolve()),str(binary),str(output),str(WINDOW_DAYS),
                        str(execution.cost_per_side),str(execution.position_threshold),
                        str(execution.short_borrow_apr or 0.),str(execution.maintenance_margin or 0.),
                        str(pbo_path)],check=True)
        windows=pd.read_csv(output)
        stats=np.fromfile(pbo_path,dtype="<f8").reshape(len(grid),2*PBO_BLOCKS+2)
    if len(windows)!=nd-WINDOW_DAYS+1:
        raise RuntimeError("Incomplete weight search.")
    pbo=pbo_from_stats(stats,nd,fit_dir,annualization=annualization)
    col=[f"weight_{i+1}" for i in range(n)]
    valid=windows.tied_grid_points>0
    values=windows.loc[valid,col].to_numpy(dtype=float)
    windows.insert(0,"start_utc",start+pd.to_timedelta(windows.start_day,unit="D"))
    windows.insert(1,"last_day_end_utc",start+pd.to_timedelta(windows.end_day+1,unit="D"))
    if "best_net_sharpe" in windows: windows["best_net_sharpe"] *= np.sqrt(annualization/365.)
    windows.to_csv(fit_dir/"weight_windows.csv",index=False)
    if not len(values):
        return finish(equal,"NO_VALID_WEIGHT_WINDOWS",pbo=pbo)
    if not np.isfinite(values).all() or (values<0).any() or not np.allclose(values.sum(axis=1),1.):
        raise RuntimeError("Invalid averaged window winners.")
    w=values.mean(axis=0); w/=w.sum()
    return finish(w,"TRAINED",grid_combinations=len(grid),grid_divisions=divisions,
                  training_days=nd,valid_windows=len(values),total_windows=len(windows),
                  start=start.isoformat(),pbo=pbo)


def _target(scores,position,w):
    if not len(w):
        return np.zeros(len(scores))
    a=np.maximum(scores,0.) if position=="long_cash" else scores
    return np.clip(a@w,0. if position=="long_cash" else -1.,1.)
