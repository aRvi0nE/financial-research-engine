"""Run-local resource policy; not part of the statistical protocol."""
from collections import deque, OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import pandas as pd

_CURRENT=ContextVar("research_runtime",default=None)

def recommended_workers():
    logical=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    # Conservative physical-core approximation; Ryzen 2700X: 8 (16 logical).
    workers=max(1,min(8,logical//2))
    # WSL's exposed MemTotal (not the Windows host RAM) and container limit.
    budgets=[]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"): budgets.append(int(line.split()[1])*1024)
    except OSError: pass
    for path in ("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try: budgets.append(int(Path(path).read_text().strip()))
        except (OSError,ValueError): pass
    if budgets:
        gib=min(budgets)/1024**3
        workers=min(workers,1 if gib<6 else 2 if gib<12 else 4 if gib<20 else 8)
    return workers

class Runtime:
    def __init__(self,workers,share,scratch_dir=None,checkpoint_dir=None):
        self.workers=workers; self.share=share; self.memo=OrderedDict(); self.memo_bytes=0
        self.processes=None; self.threads=None
        self.scratch_dir=Path(scratch_dir).expanduser() if scratch_dir else None
        if self.scratch_dir is not None: self.scratch_dir.mkdir(parents=True,exist_ok=True)
        from .checkpoints import Checkpoints
        self.checkpoints=Checkpoints(checkpoint_dir) if checkpoint_dir and share else None
        self.memo_source=None
    def pool(self,kind):
        if kind=="thread":
            if self.threads is None: self.threads=ThreadPoolExecutor(max_workers=self.workers)
            return self.threads
        if self.processes is None:
            self.processes=ProcessPoolExecutor(max_workers=self.workers,mp_context=get_context("spawn"))
        return self.processes
    def memo_get(self,key):
        self.memo_source=None
        if key not in self.memo:
            value=self.checkpoints.get(key) if self.checkpoints is not None else None
            if value is not None: self.memo_source="checkpoint"
            return value
        self.memo.move_to_end(key)
        self.memo_source="memory"
        return self.memo[key][0]
    def memo_put(self,key,value,size):
        # Only small aggregate plans and inference tables; never full panels.
        if self.checkpoints is not None: self.checkpoints.put(key,value)
        limit=64*1024**2
        if size>limit//2: return
        if key in self.memo:
            _,old=self.memo.pop(key); self.memo_bytes-=old
        while self.memo and self.memo_bytes+size>limit:
            _,(_,old)=self.memo.popitem(last=False); self.memo_bytes-=old
        self.memo[key]=(value,size); self.memo_bytes+=size
    def release_processes(self):
        if self.processes is not None:
            self.processes.shutdown(wait=True,cancel_futures=True)
            self.processes=None
    def close(self):
        for p in (self.processes,self.threads):
            if p is not None: p.shutdown(wait=True,cancel_futures=True)
        self.memo.clear()

@contextmanager
def runtime(workers=None, *, share=True, scratch_dir=None, checkpoint_dir=None):
    n=recommended_workers() if workers is None else workers
    if type(n) is not int or n<1: raise ValueError("workers must be a positive integer.")
    if _CURRENT.get() is not None: raise RuntimeError("Nested research runtime.")
    # Avoid an 8-process x 16-BLAS-thread oversubscription. Spawned workers
    # inherit these before importing NumPy; parent BLAS may already be loaded.
    names=("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS")
    old={k:os.environ.get(k) for k in names}
    if n>1:
        for k in names: os.environ[k]="1"
    state=Runtime(n,share,scratch_dir,checkpoint_dir); token=_CURRENT.set(state)
    old_tempdir=tempfile.tempdir
    if state.scratch_dir is not None: tempfile.tempdir=str(state.scratch_dir.resolve())
    try:
        with pd.option_context("mode.copy_on_write",True): yield state
    finally:
        try: state.close()
        finally:
            _CURRENT.reset(token)
            tempfile.tempdir=old_tempdir
            if n>1:
                for k,v in old.items():
                    if v is None: os.environ.pop(k,None)
                    else: os.environ[k]=v

def current():
    return _CURRENT.get()

def ordered_map(fn,items,*,kind="process",parallel=True,max_pending=None):
    """Bound in-flight tasks to worker count; preserve serial row/order semantics."""
    state=current()
    if state is None or state.workers==1 or not parallel:
        for item in items: yield fn(item)
        return
    if kind not in ("process","thread"): raise ValueError("Unknown worker type")
    executor=state.pool(kind); it=iter(items); pending=deque()
    slots=state.workers if max_pending is None else min(state.workers,max(1,max_pending))
    try:
        for _ in range(slots):
            try: item=next(it)
            except StopIteration: break
            pending.append(executor.submit(fn,item))
        while pending:
            f=pending.popleft()
            result=f.result()
            yield result
            try: item=next(it)
            except StopIteration: continue
            pending.append(executor.submit(fn,item))
    finally:
        for f in pending: f.cancel()
