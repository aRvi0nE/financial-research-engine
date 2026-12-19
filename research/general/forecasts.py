"""Causal sampling continuation and strategy signal alignment."""
import numpy as np
import pandas as pd
from .spec import StrategySpec, ParameterSweep

from research import sampling
from research.prices import validate_prices

def fixed_representations(data, recorded, configurations):
    """Continue the selected bar constructions through the test period.

    Keep the original evaluation origin. Activity thresholds use only the
    preceding completed UTC days, and bars may cross the split boundary.
    No sampling-method ranking is done on any test price or activity.
    """
    x, absent = sampling._prepare(
        data, "bars", "timestamp", None, None, "close", "volume",
        "quote_volume", "trade_count"
    )
    history_start = pd.Timestamp(recorded["calibration_start"])
    eval_start = pd.Timestamp(recorded["calibration_end"])
    end = x.index[-1]
    a = x.index.searchsorted(history_start, side="right")
    b = x.index.searchsorted(eval_start, side="right")
    history = x.iloc[a:]
    evaluation = x.iloc[b:]
    if history.empty or evaluation.empty:
        raise ValueError("Insufficient sampling history.")
    day_ids = sampling._daily_ids(history.index, history_start)
    days = int(day_ids[-1])+1  # includes the possibly unfinished last day
    eval_ids = day_ids[b-a:]
    trailing_days = int(recorded["adaptive_days"])
    selected = {}
    for representation in dict.fromkeys(r for r, _ in configurations):
        method = recorded["selected_methods"][representation]
        if method is None:
            raise ValueError(f"No original sampling method for {representation}.")
        if method == "time":
            bars = sampling._time_bars(evaluation, representation)
        else:
            if method in absent or method not in history:
                raise ValueError(f"Original sampling activity is unavailable: {method}")
            step = sampling._frequency_step(representation)
            count = sampling._daily_reference_counts(
                history.index, day_ids, days, step
            )
            daily_activity = np.bincount(
                day_ids, weights=history[method].to_numpy(dtype=float),
                minlength=days
            )
            prior_count = sampling._rolling_previous_sum(count, trailing_days)
            prior_activity = sampling._rolling_previous_sum(daily_activity, trailing_days)
            thresholds = sampling._adaptive_thresholds(
                prior_activity, prior_count, method
            )
            bars, _ = sampling.adaptive_activity_bars(
                evaluation, method, eval_ids, thresholds
            )
        # Never publish a reference time bar before its scheduled close.
        selected[representation] = bars.loc[bars.index <= end]
    return selected


def candidate_bank(spec):
    """Stable IDs, actual parameter objects, and ordered sweep coordinates."""
    bank={}
    for i,sw in enumerate(spec.sweeps):
        for j,(value,coord,label) in enumerate(zip(sw.values,sw.coordinates,sw.labels)):
            key=f"{i}:{j}"
            bank[key]={"sweep":sw.name,"sweep_index":i,"index":j,
                       "value":value,"coordinate":float(coord),"label":label,
                       "horizon":sw.return_horizon_days,
                       "reference_value":None if sw.reference_values is None else sw.reference_values[j]}
    return bank


def checked_forecast(close,fn,value):
    state=fn(close,value)
    if not isinstance(state,pd.Series) or not state.index.equals(close.index):
        raise ValueError("Forecast must return a Series on the completed-bar index.")
    a=state.to_numpy(dtype=float)
    valid=np.isfinite(a)
    if np.isinf(a).any() or (np.abs(a[valid])>1).any():
        raise ValueError("Forecast must use the [-1,+1] scale, with NaN for warm-up.")
    if valid.any() and not valid[np.flatnonzero(valid)[0]:].all():
        raise ValueError("NaN forecasts are permitted only during initial warm-up.")
    return a


def reference_specification(spec,bank):
    """Deduplicate original parameters, keeping the full reference search."""
    if spec.reference_forecast is None:
        return None,{}
    values=[]
    ids={}
    mapping={}
    for cid,param in bank.items():
        value=param["reference_value"]
        key=repr(value)
        if key not in ids:
            ids[key]=f"0:{len(values)}"
            values.append(value)
        mapping[cid]=ids[key]
    # A reference parameter is meaningful if at least one of its
    # corresponding strategy parameters is allowed on that representation.
    allowed=None
    if spec.parameter_allowed is not None:
        by_reference={}
        for cid,param in bank.items():
            by_reference.setdefault(repr(param["reference_value"]),[]).append(param["value"])
        def allowed(representation,value):
            return any(spec.parameter_allowed(representation,p)
                       for p in by_reference.get(repr(value),()))
    base=StrategySpec(spec.name+"_reference",spec.reference_forecast,
        (ParameterSweep("reference",tuple(values),tuple(range(len(values)))),),
        frequencies=spec.frequencies,parameter_allowed=allowed)
    return base,mapping


def forecasts_at(close,spec,params,times,side):
    """One interface for sampled-bar forecasts and elapsed-time forecasts."""
    if side not in ("left","right"):
        raise ValueError("Invalid as-of alignment.")
    if spec.forecast_at is not None:
        out=np.asarray(spec.forecast_at(close,tuple(params),times,side),dtype=float)
        if out.shape!=(len(times),len(params)):
            raise ValueError("forecast_at must return one value per query and parameter.")
        for a in out.T:
            valid=np.isfinite(a)
            if np.isinf(a).any() or (np.abs(a[valid])>1).any():
                raise ValueError("Invalid clock-aware forecast.")
            if valid.any() and not valid[np.flatnonzero(valid)[0]:].all():
                raise ValueError("Missing forecast after warm-up.")
        return out
    idx=close.index.as_unit("ns")
    at=idx.searchsorted(times,side=side)-1
    known=at>=0
    out=np.full((len(times),len(params)),np.nan)
    for k,value in enumerate(params):
        state=checked_forecast(close,spec.forecast,value)
        out[known,k]=state[at[known]]
    return out


def event_matrix(bars,events,spec,bank):
    times=pd.DatetimeIndex(events.timestamp).as_unit("ns")
    columns={}
    for r,raw in bars.items():
        close=validate_prices(raw)
        candidates=[cid for cid,param in bank.items()
                    if spec.parameter_allowed is None
                    or spec.parameter_allowed(r,param["value"])]
        if not candidates:
            continue
        out=forecasts_at(close,spec,[bank[cid]["value"] for cid in candidates],times,"right")
        for k,cid in enumerate(candidates):
            columns[(r,cid)]=out[:,k]
    X=pd.DataFrame(columns,index=times)
    X.columns=pd.MultiIndex.from_tuples(list(X.columns),names=["representation","parameter"])
    X.index.name="timestamp"
    # Missing-for-all-event forecasts are untestable, not a reason to discard
    # every event from the otherwise valid parameter family.
    X=X.dropna(axis=1,how="all")
    if X.shape[1]==0:
        return X.iloc[:0]
    return X.dropna(how="any")


def evaluation_scores(history,eval_times,reps,info,prior,spec,bank):
    if not reps:
        return np.empty((len(eval_times),0),dtype=float)
    bars=fixed_representations(history,info["sampling"],reps)
    scores=np.empty((len(eval_times),len(reps)),dtype=float)
    for r in dict.fromkeys(r for r,_ in reps):
        positions=[i for i,(rr,_) in enumerate(reps) if rr==r]
        configs=[reps[i] for i in positions]
        params=[bank[cid]["value"] for _,cid in configs]
        close=validate_prices(bars[r])
        fitted=forecasts_at(close,spec,params,prior.index.as_unit("ns"),"right")
        if not np.array_equal(fitted,prior.loc[:,configs].to_numpy(dtype=float)):
            raise RuntimeError(f"Forecast history changed when extended: {r}")
        current=forecasts_at(close,spec,params,eval_times,"left")
        if not np.isfinite(current).all():
            raise RuntimeError(f"Forecast unavailable during evaluation: {r}")
        scores[:,positions]=current
    return scores
