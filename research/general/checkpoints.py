"""Atomic, exact completed selection-stage caches; no pickle or P&L reuse."""
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd


def _json(value):
    return json.dumps(value,separators=(",",":"),allow_nan=True,
                      default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x))))


class Checkpoints:
    def __init__(self,root):
        self.root=Path(root).expanduser(); self.root.mkdir(parents=True,exist_ok=True)
        self.versions=(1,platform.python_version(),np.__version__,pd.__version__)

    def path(self,key):
        digest=hashlib.sha256(_json([self.versions,key]).encode()).hexdigest()
        return self.root/f"{digest}.json"

    def get(self,key):
        path=self.path(key)
        if not path.exists(): return None
        record=json.loads(path.read_text())
        if record["key"]!=_json([self.versions,key]) or hashlib.sha256(record["payload"].encode()).hexdigest()!=record["sha256"]:
            raise ValueError(f"Invalid research checkpoint: {path}; remove this checkpoint to rebuild it.")
        p=json.loads(record["payload"])
        if p["kind"]=="table":
            v=pd.DataFrame(p["rows"],columns=p["columns"]).astype(dict(zip(p["columns"],p["dtypes"])))
            v.attrs=p["attrs"]
            return v
        if p["kind"]=="holding":
            records,own,union,hs,block,details=p["value"]
            return (records,{k:{r:tuple(v) for r,v in x.items()} for k,x in own.items()},
                    {r:tuple(v) for r,v in union.items()},tuple(hs),block,details)
        raise ValueError(f"Unknown research checkpoint type: {path}")

    def put(self,key,value):
        if isinstance(value,pd.DataFrame):
            # Inference rows are RangeIndex, strings, bools and numeric values.
            if not value.index.equals(pd.RangeIndex(len(value))): raise ValueError("Invalid checkpoint table index")
            p=dict(kind="table",columns=list(value.columns),dtypes=list(map(str,value.dtypes)),
                   rows=value.to_numpy(dtype=object).tolist(),attrs=value.attrs)
        elif key[1]=="holding_time_calibration": p=dict(kind="holding",value=value)
        else: raise ValueError("Unsupported selection checkpoint")
        payload=_json(p); path=self.path(key)
        record=dict(key=_json([self.versions,key]),payload=payload,sha256=hashlib.sha256(payload.encode()).hexdigest())
        with tempfile.NamedTemporaryFile(dir=self.root,mode="w",suffix=".partial",delete=False) as f:
            tmp=Path(f.name)
            try:
                f.write(_json(record));f.flush();os.fsync(f.fileno())
                os.replace(tmp,path)
            finally: tmp.unlink(missing_ok=True)
