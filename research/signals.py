"""Align any causal binary strategy with CUSUM event times."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from research.prices import validate_prices
from strategies.donchian import donchian_signal, _donchian

def _event_index(events: pd.DataFrame, timestamp_col: str) -> pd.DatetimeIndex:
    if not isinstance(events, pd.DataFrame) or timestamp_col not in events:
        raise ValueError(f"events must be a DataFrame with {timestamp_col!r}.")
    if not events.columns.is_unique or events.empty:
        raise ValueError("Events must be nonempty and have unique column names.")
    if pd.api.types.is_numeric_dtype(events[timestamp_col]):
        raise ValueError("Convert numeric event timestamps to UTC datetimes first.")
    times = pd.DatetimeIndex(pd.to_datetime(events[timestamp_col], utc=True, errors="raise"))
    if times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Event timestamps must be valid, chronological and unique.")
    return times


def build_feature_matrix(
    sampled_bars: Mapping[str, pd.Series],
    events: pd.DataFrame,
    *,
    strategy: Callable,
    parameters: Sequence,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal features at the common CUSUM event timestamps.

    strategy(close, parameter) must return an indexed Series of +1/-1
    signals, with NaN during warm-up. Only the last completed sampled bar
    at or before each event is used. Retain the same events for all
    configurations; no forward-looking fill or future outcomes are used.
    """
    if not sampled_bars or not isinstance(sampled_bars, Mapping):
        raise ValueError("Provide the chosen sampling representations.")
    if isinstance(parameters, (str, bytes)):
        raise ValueError("parameters must be a sequence, e.g. ('12h', '3D').")
    params = tuple(parameters)
    names = tuple(str(param) for param in params)
    if not params or len(set(names)) != len(names):
        raise ValueError("Provide distinct, nonempty strategy parameters.")
    if strategy is donchian_signal:
        durations = [pd.Timedelta(param) for param in params]
        if len(set(durations)) != len(durations):
            raise ValueError("Donchian lookback durations must be distinct.")
    event_times = _event_index(events, timestamp_col)

    values = {}
    for representation, raw_close in sampled_bars.items():
        if not isinstance(representation, str) or not representation:
            raise ValueError("Representation names must be nonempty strings.")
        close = validate_prices(raw_close)
        # One as-of alignment per representation, reused across parameters.
        positions = close.index.searchsorted(event_times, side="right") - 1
        known = positions >= 0
        for param, name in zip(params, names):
            # Avoid validating millions of identical prices per lookback.
            state = _donchian(close, param) if strategy is donchian_signal else strategy(close, param)
            if not isinstance(state, pd.Series) or not state.index.equals(close.index):
                raise ValueError("Strategy must return a Series on the input bar index.")
            a = pd.to_numeric(state, errors="raise").to_numpy(dtype=np.float64)
            if not (np.isnan(a) | np.isin(a, [-1, 1])).all():
                raise ValueError(f"{representation}/{name}: strategy signals must be +1, -1, or NaN during warm-up.")
            feature = np.full(len(event_times), np.nan, dtype=np.float64)
            feature[known] = a[positions[known]]
            values[(representation, name)] = feature

    X = pd.DataFrame(values, index=event_times)
    X.index.name = "timestamp"
    X.columns = pd.MultiIndex.from_tuples(X.columns, names=["representation", "parameter"])
    valid = X.notna().all(axis=1).to_numpy()
    if not valid.any():
        raise ValueError(
            "No common events have every feature available. More causal warm-up price history is required."
        )
    X = X.iloc[np.flatnonzero(valid)].copy()
    aligned = events.iloc[np.flatnonzero(valid)].copy()
    aligned[timestamp_col] = event_times[valid]
    aligned.index = X.index
    X.attrs.update(
        input_events=len(event_times),
        retained_events=len(X),
        dropped_events=int((~valid).sum()),
        strategy=getattr(strategy, "__name__", type(strategy).__name__),
        parameters=names,
        representations=tuple(sampled_bars),
    )
    return X, aligned
