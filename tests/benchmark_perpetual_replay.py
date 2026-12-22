"""Synthetic kernel timing only; run PYTHONPATH=. python tests/benchmark_perpetual_replay.py."""
from time import perf_counter
from statistics import median
import numpy as np
from research.general.perpetual_sleeves import replay_pairs
from research.general.perpetual_native import replay_pairs_native,_load

def main():
    rng=np.random.default_rng(42);n=30_000;m=61
    p=np.exp(np.cumsum(rng.normal(0,.001,(n,m)),axis=0))*100
    ev=np.zeros((n,m-1),bool);act=ev.copy()
    for j in range(m-1):
        starts=np.arange(j%20,n-12,80)
        ev[starts,j]=True
        for s in starts: act[s:s+10,j]=True
    b=np.ones(ev.shape); rate=np.zeros(p.shape); seen=np.zeros(p.shape,bool); fresh=np.ones(p.shape,bool)
    args=(p,ev,act,b,rate,seen,fresh,1,30,.001,.1); kw=dict(frequency="5min")
    _load() # exclude first compilation from timing
    results=[]
    for fn in (replay_pairs,replay_pairs_native):
        ts=[]
        for _ in range(3):
            start=perf_counter();curve,report=fn(*args,**kw);ts.append(perf_counter()-start)
        results.append((curve,report,median(ts)))
        print(f"{fn.__name__}: {median(ts):.6f} seconds (median of 3)")
    x,d,a=results[0];y,e,b=results[1]
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=2e-10)
    assert d["entries"]==e["entries"] and d["exits"]==e["exits"]
    print(f"Kernel speedup: {a/b:.1f}x; max absolute equity error: {np.max(np.abs(x-y)):.3g}")
if __name__=="__main__": main()
