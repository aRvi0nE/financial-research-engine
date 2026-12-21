"""Source identity for run manifests."""
import hashlib
import inspect
from pathlib import Path

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _strategy_identity(spec):
    # File hash captures edits to local helper functions in the same source
    # file. The caller must increment version for other external dependencies.
    file=inspect.getsourcefile(spec.forecast)
    if not file or not Path(file).is_file():
        raise ValueError("Define forecasts in a Python source file for reproducible caching.")
    callbacks={}
    for name in ("forecast_at","reference_forecast","parameter_allowed"):
        fn=getattr(spec,name)
        if fn is not None:
            location=inspect.getsourcefile(fn)
            if not location or not Path(location).is_file():
                raise ValueError(f"{name} must be defined in a Python source file.")
            callbacks[name]={"name":fn.__qualname__,"sha256":_sha(location)}
    return {"name":spec.name,"version":spec.version,"forecast":spec.forecast.__qualname__,
            "source_sha256":_sha(file),"callbacks":callbacks,
            "frequencies":list(spec.frequencies),
            "sweeps":[dict(name=s.name,values=repr(s.values),coordinates=list(s.coordinates),
            labels=list(s.labels),return_horizon_days=s.return_horizon_days,
            reference_values=repr(s.reference_values)) for s in spec.sweeps]}
