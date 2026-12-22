"""Compiled continuous-pair ledger, preserving the reference Python rules."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd
from .pipeline import ExecutionBlocked

class Mat(C.Structure):
    _fields_=[("p",C.c_void_p),("rs",C.c_int64),("cs",C.c_int64)]

@lru_cache(maxsize=1)
def _load():
    source=Path(__file__).with_name("_perpetual_replay.cpp")
    # Keep compiled binaries out of the repo. Unique temporary directory
    # avoids simultaneous writers; loaded shared objects survive unlinking.
    root=tempfile.TemporaryDirectory(prefix="perpetual_native_")
    target=Path(root.name)/"replay.so"
    subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared","-ffp-contract=off",str(source),"-o",str(target)],check=True)
    lib=C.CDLL(str(target)); fn=lib.replay
    ip=C.POINTER(C.c_int64); dp=C.POINTER(C.c_double)
    fn.argtypes=[C.POINTER(Mat),C.c_int64,C.c_int64,C.c_int64,C.c_int64,C.c_double,C.c_double,
                 C.c_int64,C.c_int64,ip,ip,dp,ip,dp,ip,ip,ip]
    fn.restype=C.c_int
    return root,lib,fn

def replay_pairs_native(prices,event,active,beta,rate,seen,fresh,side,slots,cost,maintenance,*,close_before_boundary=False,frequency="1h",
                 first_funding=None,delisting_indices=None,symbols=None,index=None,zero_volume=None,
                 allow_missing_funding_price_proxy=False):
    p=np.asarray(prices,dtype=np.float64)
    if p.ndim!=2: raise ValueError("Invalid pair execution inputs.")
    n,columns=p.shape;m=columns-1
    if n<1 or m<0 or side not in (-1,1) or slots<1: raise ValueError("Invalid pair execution inputs.")
    inputs=[p]
    for x,dtype,shape in ((event,np.bool_,(n,m)),(active,np.bool_,(n,m)),(beta,np.float64,(n,m)),
                          (rate,np.float64,p.shape),(seen,np.bool_,p.shape),(fresh,np.bool_,p.shape),
                          (zero_volume,np.bool_,p.shape)):
        if x is None and len(inputs)==7: inputs.append(None);continue
        x=np.asarray(x,dtype=dtype)
        if x.shape!=shape: raise ValueError("Invalid pair execution inputs.")
        inputs.append(x)
    mats=(Mat*8)(*(Mat() if x is None else Mat(x.ctypes.data, x.strides[0]//x.itemsize,x.strides[1]//x.itemsize) for x in inputs))
    first=np.ascontiguousarray(np.zeros(m+1,dtype=np.int64) if first_funding is None else first_funding,dtype=np.int64)
    deadline=np.ascontiguousarray(np.full(m,n,dtype=np.int64) if delisting_indices is None else delisting_indices,dtype=np.int64)
    if first.shape!=(m+1,) or deadline.shape!=(m,): raise ValueError("Invalid contract/funding availability indices.")
    curve=np.empty(n);counts=np.zeros(8,np.int64);stats=np.zeros(5)
    missing=np.zeros(m+1,np.int64);bad=missing.copy();i=np.zeros(1,np.int64)
    ip=lambda x:x.ctypes.data_as(C.POINTER(C.c_int64))
    dp=lambda x:x.ctypes.data_as(C.POINTER(C.c_double))
    last_trade=n-2 if close_before_boundary and n>=2 else n-1
    _,_,fn=_load()
    result=fn(mats,n,m,side,slots,cost,maintenance,last_trade,bool(allow_missing_funding_price_proxy),
              ip(first),ip(deadline),dp(curve),ip(counts),dp(stats),ip(missing),ip(bad),ip(i))
    if result==6:
        # Exact Python/NumPy fallback for near-zero collateral and margin
        # decisions, rather than altering the model with a new tolerance.
        from .perpetual_sleeves import replay_pairs
        print("      Numerical boundary encountered; using reference replay for parity",flush=True)
        return replay_pairs(prices,event,active,beta,rate,seen,fresh,side,slots,cost,maintenance,
            close_before_boundary=close_before_boundary,frequency=frequency,first_funding=first_funding,
            delisting_indices=delisting_indices,symbols=symbols,index=index,zero_volume=zero_volume,
            allow_missing_funding_price_proxy=allow_missing_funding_price_proxy)
    if result:
        bar=str(index[i[0]]) if index is not None else str(i[0])
        names=", ".join(str(symbols[j]) for j in np.flatnonzero(bad)) if symbols is not None else ""
        context=f"{bar} ({names})" if names else bar
        msg={1:"Open pair reached contract settlement without an executable exit at",2:"Missing funding coverage on held legs at",
             3:"Missing price at funding settlement at",5:"Missing funding history at prospective entry"}
        if result==4: raise ExecutionBlocked("Cannot liquidate all open pairs at phase/margin boundary.")
        if result not in msg: raise RuntimeError("Unknown native perpetual ledger error")
        raise ExecutionBlocked(f"{msg[result]} {context}.")
    entries,exits,missed,unavailable,stale,stale_marks,maxage,liquidated=map(int,counts)
    gross,tc,funding,staleamount,peak=map(float,stats)
    if not np.isfinite(curve).all() or not np.isfinite(stats).all(): raise ExecutionBlocked("Nonfinite native ledger")
    return curve,dict(entries=entries,exits=exits,missed_entries=missed,
        entries_skipped_before_funding_history=unavailable,stale_mark_pair_hours=stale*(pd.Timedelta(frequency)/pd.Timedelta("1h")),
        gross_price_pnl=gross,trading_cost=tc,funding_paid=funding,funding_stale_mark_events=stale_marks,
        funding_missing_candle_mark_events=int(missing.sum()),
        funding_missing_candle_marks_by_symbol={str(symbols[j] if symbols is not None else j):int(v) for j,v in enumerate(missing) if v},
        funding_stale_mark_max_minutes=float(maxage*(pd.Timedelta(frequency)/pd.Timedelta("1min"))),
        funding_stale_mark_abs_amount=staleamount,max_observed_gross_to_equity=peak,
        modeled_liquidation=bool(liquidated),ending_equity=float(curve[-1]))
