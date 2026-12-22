"""Chronological assembly of large synchronized observation matrices.

Temporary disk mappings preserve exact signal/target dtypes and ordering.
Only one worker result at a time is staged. No statistical subsampling.
"""
import tempfile
import numpy as np
import pandas as pd


def assemble(parts,configs,horizons,*,spill=False):
    if not spill:
        rows=[]; yy=[]; stamps=[]; symbols=[]
        for part in parts:
            if part is None: continue
            symbol,scores,targets,ts=part
            rows.append(scores);yy.append(targets);stamps.append(ts)
            symbols.extend([symbol]*len(ts))
        if rows:
            ix=pd.MultiIndex.from_arrays([pd.to_datetime(np.concatenate([t.as_unit("ns").asi8 for t in stamps]),unit="ns",utc=True),symbols],names=["timestamp","instrument"])
            return (pd.DataFrame(np.concatenate(rows),index=ix,columns=configs).sort_index(),
                    pd.DataFrame(np.concatenate(yy),index=ix,columns=horizons).sort_index())
        ix=pd.MultiIndex.from_arrays([pd.DatetimeIndex([],tz="UTC"),[]],names=["timestamp","instrument"])
        return pd.DataFrame(index=ix,columns=configs),pd.DataFrame(index=ix,columns=horizons)
    # Separate temporary files are removed automatically on close; the output
    # arrays keep their OS mappings alive until the DataFrames are released.
    with tempfile.TemporaryFile() as xfile,tempfile.TemporaryFile() as yfile:
        stamps=[]; names=[]; counts=[]
        for part in parts:
            if part is None: continue
            symbol,scores,targets,ts=part
            names.append(symbol);counts.append(len(ts));stamps.append(ts.as_unit("ns").asi8)
            xfile.write(np.ascontiguousarray(scores,dtype=np.float32).tobytes())
            yfile.write(np.ascontiguousarray(targets,dtype=np.float64).tobytes())
        if not counts: return assemble((),configs,horizons)
        total=sum(counts)
        times=np.concatenate(stamps)
        names_sorted=pd.Index(sorted(names))
        labels=np.repeat(names_sorted.get_indexer(names).astype(np.int32),counts)
        order=np.lexsort((labels,times))
        unique,inverse=np.unique(times[order],return_inverse=True)
        ix=pd.MultiIndex(levels=[pd.to_datetime(unique,unit="ns",utc=True),names_sorted],
                         codes=[inverse,labels[order]],names=["timestamp","instrument"])
        dest=np.empty(total,dtype=np.intp);dest[order]=np.arange(total)
        del times,order,labels,inverse,stamps
        # Fortran layout gives contiguous candidate/horizon columns for the
        # existing inference loop; populate in bounded column batches to
        # avoid simultaneously faulting all fine-grid output pages.
        xfile.flush();yfile.flush()
        xs=np.memmap(xfile,mode="r",shape=(total,len(configs)),dtype=np.float32)
        ys=np.memmap(yfile,mode="r",shape=(total,len(horizons)),dtype=np.float64)
        with tempfile.TemporaryFile() as xo,tempfile.TemporaryFile() as yo:
            X=np.memmap(xo,mode="w+",shape=xs.shape,dtype=xs.dtype,order="F")
            Y=np.memmap(yo,mode="w+",shape=ys.shape,dtype=ys.dtype,order="F")
            for src,dst in ((xs,X),(ys,Y)):
                # One sorted column has bounded scratch size.
                for j in range(src.shape[1]):
                    dst[dest,j]=src[:,j]
                dst.flush()
            return pd.DataFrame(X,index=ix,columns=configs,copy=False),pd.DataFrame(Y,index=ix,columns=horizons,copy=False)
