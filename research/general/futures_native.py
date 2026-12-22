"""Compile the shared contract-accounting kernel once per process."""
import ctypes
from functools import lru_cache
from pathlib import Path
import tempfile
import subprocess
import numpy as np

@lru_cache(maxsize=1)
def _load():
    # Keep directory and library alive for the process; no stale binary cache.
    tmp=tempfile.TemporaryDirectory(prefix="futures_native_")
    path=Path(tmp.name)/"replay.so"
    try:
        subprocess.run(["g++","-O3","-std=c++17","-fopenmp","-ffp-contract=off",
                        "-shared","-fPIC",str(Path(__file__).with_name("_futures_replay.cpp")),
                        "-o",str(path)],check=True)
    except (OSError,subprocess.CalledProcessError) as exc:
        tmp.cleanup()
        raise RuntimeError("NQ execution requires g++ with OpenMP (sudo apt install g++).") from exc
    lib=ctypes.CDLL(str(path))
    d=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    u=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    i=np.ctypeslib.ndpointer(np.int64,flags="C_CONTIGUOUS")
    fn=lib.replay_contracts
    fn.argtypes=[d,d,u,d,d,u,d,i,d,u]+[ctypes.c_int64]*3+[ctypes.c_double]*4+[ctypes.c_int]*3
    fn.restype=ctypes.c_int
    return tmp,lib,fn

def simulate_native(raw,target,force,ends,s,liquidate_end,return_flags=False):
    n,k=target.shape
    arrays=[np.ascontiguousarray(raw[c],dtype=np.float64) for c in ("price","cost","next_price","next_cost")]
    price,cost,new,new_cost=arrays
    roll=np.ascontiguousarray(raw.roll,dtype=np.uint8)
    force=np.ascontiguousarray(force,dtype=np.uint8)
    if n==0 or not np.isfinite(price).all() or not np.isfinite(cost).all() or not np.isfinite(new[roll.astype(bool)]).all() or not np.isfinite(new_cost[roll.astype(bool)]).all():
        raise ValueError("Invalid raw execution ledger.")
    ends=np.ascontiguousarray(ends,dtype=np.int64)
    if len(ends)==0 or ends[0]<0 or ends[-1]>=n or (np.diff(ends)<=0).any():
        raise ValueError("Invalid output indices.")
    out=np.empty((len(ends),k))
    flags=np.zeros((k,2),dtype=np.uint8)
    _,_,fn=_load()
    result=fn(price,cost,roll,new,new_cost,force,np.ascontiguousarray(target.T),ends,out,flags,
              n,k,len(ends),s.capital_usd,s.multiplier_usd,s.initial_margin_usd,
              s.maintenance_margin_usd,s.max_contracts,s.position=="long_cash",liquidate_end)
    if result!=0 or not np.isfinite(out).all():
        raise RuntimeError("Invalid native execution result.")
    return (out,flags) if return_flags else out
