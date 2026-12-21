"""Causal sampling continuation and forecast alignment."""
import numpy as np
import pandas as pd
from research import sampling

def fixed_representations(data, recorded, configurations):
    """Continue the selected bar constructions through the test period.

    Keep the original evaluation origin. Activity thresholds use only the
    preceding completed UTC days, and bars may cross the split boundary.
    No sampling-method ranking is done on any test price or activity.
    """
    if recorded.get("clock") == "synthetic_observation_sequence":
        from research.market_sampling import continue_market_sampling
        return continue_market_sampling(data, recorded, configurations)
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
