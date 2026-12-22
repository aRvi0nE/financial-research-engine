"""Atomic representative checkpoints, bound to exact phase inputs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
def write_json(path,value):
    path=Path(path); tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+"\n")
    tmp.replace(path)

def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str,allow_nan=False).encode()).hexdigest()

def content_hash(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): digest.update(chunk)
    return digest.hexdigest()

class RepresentativeCheckpoints:
    def __init__(self,out,phase,days):
        self.root=Path(out)/"representatives";self.root.mkdir(parents=True,exist_ok=True)
        self.phase=identity(phase);self.days=days
    def _path(self,label):
        return self.root/(hashlib.sha256(label.encode()).hexdigest()+".json")
    def read(self,label):
        p=self._path(label)
        if not p.exists(): return None
        r=json.loads(p.read_text())
        record=r["record"]
        if identity(record)!=r["sha256"]: raise ValueError(f"Corrupt representative checkpoint: {p}")
        if record["phase"]!=self.phase or record["label"]!=label:
            raise ValueError(f"Incompatible representative checkpoint: {p}")
        vals=np.asarray(record["daily_returns"],float)
        if vals.shape!=(len(self.days),) or not np.isfinite(vals).all() or (vals<-1).any():
            raise ValueError(f"Invalid cached representative returns: {p}")
        details=record["details"]
        if not np.isclose(np.prod(1+vals),details["ending_equity"],rtol=1e-10,atol=1e-12):
            raise ValueError(f"Cached representative equity does not reconcile: {p}")
        return pd.Series(vals,index=self.days),details
    def write(self,label,series,details):
        if not series.index.equals(self.days): raise ValueError("Invalid phase checkpoint index")
        r=dict(phase=self.phase,label=label,daily_returns=series.tolist(),details=details)
        write_json(self._path(label),dict(record=r,sha256=identity(r)))
