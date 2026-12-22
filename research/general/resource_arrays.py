"""Exact, disk-backed work arrays. No approximation or change of research clock."""
import ast
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd


def work_array(shape, dtype, *, fill=None, order="C", threshold=32*1024**2, directory=None):
    """Use unlinked disk-backed mappings for large arrays in a managed run."""
    from .runtime import current
    rt=current()
    directory=directory if directory is not None else (rt.scratch_dir if rt else None)
    dtype=np.dtype(dtype)
    if int(np.prod(shape))*dtype.itemsize>=threshold and directory is not None:
        with tempfile.TemporaryFile(dir=directory) as f:
            out=np.memmap(f,mode="w+",shape=shape,dtype=dtype,order=order)
    else:
        out=np.empty(shape,dtype=dtype,order=order)
    if fill is not None: out.fill(fill)
    return out


def row_major(values, max_chunk_bytes=32*1024**2):
    """Transpose a column-written work mapping into bar-major storage in
    bounded chunks. Avoid repeatedly dirtying the same disk pages."""
    if values.flags.c_contiguous:
        return values
    out=work_array(values.shape,values.dtype)
    rows=max(1,max_chunk_bytes//max(1,values.shape[1]*values.dtype.itemsize))
    for start in range(0,len(values),rows):
        out[start:start+rows]=values[start:start+rows]
    return out


def read_cached_panel(path, expected):
    """Load writer-native numeric columns one at a time, never a dense Arrow table.

    Preserve the original index, order, dtypes, and every observation. Scratch
    mappings are unlinked; WSL's RAM need not hold the full decompressed cache.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    path=Path(path)
    reader=pq.ParquetFile(path)
    schema=reader.schema_arrow
    meta=schema.pandas_metadata
    if not meta or len(meta.get("index_columns",[]))!=1 or not isinstance(meta["index_columns"][0],str):
        raise ValueError("Invalid cached panel index metadata.")
    index_name=meta["index_columns"][0]
    actual_index=pd.DatetimeIndex(reader.read(columns=[index_name],use_threads=False).column(0).to_pandas())
    if not actual_index.as_unit("ns").equals(expected.as_unit("ns")): raise ValueError("Cached development clock differs.")
    columns=[x for x in schema.names if x!=index_name]
    expected_names=[c["field_name"] for c in meta["columns"] if c["field_name"]!=index_name]
    if columns!=expected_names: raise ValueError("Invalid cached panel column order.")
    labels=[ast.literal_eval(c) for c in columns]
    if not all(isinstance(c,tuple) and len(c)==2 and all(isinstance(x,str) for x in c) for c in labels):
        raise ValueError("Invalid cached panel field labels.")
    axis=pd.MultiIndex.from_tuples(labels,names=[c.get("name") for c in meta["column_indexes"]])
    if axis.has_duplicates: raise ValueError("Duplicate cached panel fields.")
    # One separate Fortran-order backing block per numeric dtype. Use CoW so
    # concatenating the blocks cannot allocate a full dense duplicate.
    groups={}
    for i,c in enumerate(columns):
        typ=schema.field(c).type
        if pa.types.is_float64(typ): dtype=np.float64
        elif pa.types.is_boolean(typ): dtype=np.bool_
        else: raise ValueError(f"Unexpected cached panel field {c}: {typ}")
        groups.setdefault(dtype,[]).append(i)
    from .runtime import current
    rt=current(); directory=rt.scratch_dir if rt and rt.scratch_dir else path.parent
    blocks=[]; mapping={}
    with pd.option_context("mode.copy_on_write",True):
        for dtype,positions in groups.items():
            buf=work_array((len(expected),len(positions)),dtype,order="F",directory=directory)
            for j,i in enumerate(positions):
                values=reader.read(columns=[columns[i]],use_threads=False).column(0)
                if dtype==np.bool_ and values.null_count: raise ValueError("Null cached universe flag.")
                buf[:,j]=values.to_numpy(zero_copy_only=False)
                mapping[i]=buf[:,j]
            if isinstance(buf,np.memmap): buf.flush()
            blocks.append(pd.DataFrame(buf,index=expected,columns=axis[positions],copy=False))
        out=pd.concat(blocks,axis=1,copy=False).reindex(columns=axis,copy=False)
        # Fail explicitly if a changed Pandas implementation copies the
        # mapped columns. This is a cache reader, not a reconstruction.
        for i,col in enumerate(axis):
            if not np.shares_memory(out[col].to_numpy(copy=False),mapping[i]):
                raise RuntimeError("Pandas unexpectedly copied disk-backed panel columns.")
    return out


def panel_digest(data, chunk=32768):
    """Byte-identical row hash to hashing the full numeric panel at once."""
    sha=hashlib.sha256()
    for i in range(0,len(data),chunk):
        sha.update(pd.util.hash_pandas_object(data.iloc[i:i+chunk],index=True).to_numpy().tobytes())
    return sha.hexdigest()
