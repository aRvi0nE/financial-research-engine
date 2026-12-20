"""Step 1: rank financial sampling methods without using strategy performance.

Dependencies: numpy, pandas >= 2.0. All dates are UTC.

Basic usage (already-separated TRAINING data):
    import pandas as pd
    from research import sampling
    data = pd.read_csv("BTCUSDT_1m_train.csv")
    ranking = sampling.rank_sampling(data)
    print(ranking.to_string(index=False))
    print(ranking.attrs["selected_methods"])

Input for source="bars": a timestamp column (or DatetimeIndex) and close.
Optional ACTUAL traded volume, quote_volume (traded value), trade_count.
Timestamps must be candle CLOSE/availability times, not opening times.
If timestamps are numeric, explicitly provide timestamp_unit ("ms", "us", etc.).
Source bars must not be coarser than the reference time frequency. Activity bars
from aggregate source bars are approximations: a source bar is never split.

Input for source="trades": timestamp, price, quantity. Each row represents
ONE actual trade, sorted in execution order; same timestamps are allowed.
Dollar value = price * quantity. Do not pass quote updates, tick volume,
or bid/ask order sizes as actual executed volume or trade counts.

The function treats all supplied data as TRAINING unless training_end is
provided; then the cutoff is exclusive. No holdout data is needed.

Selection protocol:
    1. Evaluate on a common UTC interval after the original first 20% of
       training time has elapsed and at least 30 complete days are available.
    2. Compare 1min (time only), 5min, 15min, 1h, 4h reference frequencies.
       A supplied single frequency overrides this grid.
    3. For each new activity bar, calculate its threshold using the total
       activity in the preceding 30 complete UTC days divided by the
       number of nonempty reference time bars in those same days. Round
       tick thresholds up to an integer. Freeze the threshold until that
       activity bar closes. No data from its starting day enters the target.
    4. Calculate the four original diagnostics on the same interval.
    5. Rank Pareto fronts separately at EACH frequency, then prefer
       dollar > volume > tick > time within each front.
       No statistical ranking across the different reference frequencies.

Activity bars made from source candles cannot split source observations;
    their achieved frequency may differ from the target (especially at
    short resolutions). The reported bar ratio is a diagnostic only.
    The 1min candidate is time-only as agreed. Activity bars are also
    unavailable when the reference interval is not larger than the typical
    source candle spacing. No strategy performance enters this step.

Diagnostics (UTC; log close-to-close returns):
    weekly_count_cv: population std / mean of complete weekly bar counts,
        including zero-bar weeks; periods are right-closed to match candle closes.
    mean_abs_autocorr: mean absolute Pearson autocorrelation at lags 1..10.
    monthly_variance_variation: sample variance of the sample return
        variances calculated separately for complete right-closed calendar months.
    jb_per_observation: Jarque-Bera / N = (skew^2 + excess_kurtosis^2/4)/6,
        with population central moments.

Only the mathematical minimum number of observations is enforced.
Ranking small or highly dependent samples does not establish significance.
This is a deterministic implementation of the agreed protocol, NOT a
rule specified by Lopez de Prado or a test of trading profitability.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_FREQUENCIES = ("1min", "5min", "15min", "1h", "4h")
DAY_NS = 86_400_000_000_000
PREFERENCE = ("dollar", "volume", "tick", "time")
METRICS = (
    "weekly_count_cv",
    "mean_abs_autocorr",
    "monthly_variance_variation",
    "jb_per_observation",
)


def _utc_index(values, unit: Optional[str] = None) -> pd.DatetimeIndex:
    """Parse UTC timestamps without silently guessing numeric time units."""
    if pd.api.types.is_numeric_dtype(values) and unit is None:
        raise ValueError("Numeric timestamps require timestamp_unit='ms', 'us', etc.")
    if unit is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(values, unit=unit, utc=True, errors="raise"))
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="raise"))
    if idx.hasnans:
        raise ValueError("Timestamps contain missing values.")
    return idx


def _positive_number_series(data: pd.DataFrame, column: str, *, allow_zero: bool) -> np.ndarray:
    values = pd.to_numeric(data[column], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{column!r} contains non-finite values.")
    if np.any(values < 0 if allow_zero else values <= 0):
        raise ValueError(f"{column!r} contains invalid negative or zero values.")
    return values


def _prepare(
    data: pd.DataFrame,
    source: str,
    timestamp_col: str,
    timestamp_unit: Optional[str],
    training_end,
    price_col: Optional[str],
    volume_col: Optional[str],
    dollar_col: str,
    tick_col: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    if source not in ("bars", "trades"):
        raise ValueError("source must be 'bars' or 'trades'.")
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a nonempty pandas DataFrame.")
    if data.columns.has_duplicates:
        raise ValueError("Input column names must be unique.")
    price_col = price_col or ("price" if source == "trades" else "close")
    volume_col = volume_col or ("quantity" if source == "trades" else "volume")
    if price_col not in data:
        raise ValueError(f"Missing price column {price_col!r}.")
    if timestamp_col in data:
        timestamps = _utc_index(data[timestamp_col], timestamp_unit)
    elif isinstance(data.index, pd.DatetimeIndex):
        timestamps = _utc_index(data.index)
    else:
        raise ValueError(f"Supply {timestamp_col!r} or a DatetimeIndex.")
    # No future prices or activities are validated/used in ranking.
    if training_end is not None:
        cutoff = pd.to_datetime(training_end, utc=True, errors="raise")
        if pd.isna(cutoff):
            raise ValueError("training_end is missing.")
        keep = timestamps < cutoff
        data = data.loc[keep]
        timestamps = timestamps[keep]
    if len(data) < 2:
        raise ValueError("Not enough training observations.")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Data must be sorted chronologically. Sort before calling.")
    if source == "bars" and timestamps.has_duplicates:
        raise ValueError("Source candles have duplicate timestamps.")

    x = pd.DataFrame(index=timestamps)
    x["close"] = _positive_number_series(data, price_col, allow_zero=False)
    excluded: dict[str, str] = {}

    if volume_col in data:
        x["volume"] = _positive_number_series(data, volume_col, allow_zero=True)
    else:
        excluded["volume"] = f"Missing actual traded quantity column {volume_col!r}."
    if source == "trades":
        x["tick"] = 1.0
        if "volume" in x:
            x["dollar"] = x["close"] * x["volume"]
            if not np.all(np.isfinite(x["dollar"])):
                raise ValueError("Computed traded value overflows.")
        else:
            excluded["dollar"] = "Trade quantities required for dollar bars."
    else:
        if tick_col in data:
            ticks = _positive_number_series(data, tick_col, allow_zero=True)
            if np.any(ticks != np.floor(ticks)):
                raise ValueError(f"{tick_col!r} must contain actual integer trade counts.")
            x["tick"] = ticks
        else:
            excluded["tick"] = f"Missing actual trade count column {tick_col!r}."
        if dollar_col in data:
            x["dollar"] = _positive_number_series(data, dollar_col, allow_zero=True)
        else:
            excluded["dollar"] = f"Missing actual traded value column {dollar_col!r}."

    return x, excluded


def _time_bars(x: pd.DataFrame, frequency: str) -> pd.Series:
    """Right-closed intervals (start, end], use only nonempty bars."""
    step = _frequency_step(frequency)
    # Use fixed-hour aliases for multi-day periods; the epoch origin must
    # not shift with the start of the training or evaluation slice.
    if step.value >= DAY_NS:
        frequency = f"{step.value // 3_600_000_000_000}h"
    return x["close"].resample(
        frequency, origin="epoch", label="right", closed="right"
    ).last().dropna()


def activity_bars(x: pd.DataFrame, activity: str, threshold: float) -> pd.Series:
    """Aggregate sequential rows into threshold bars; keep last price/time.

    Include the entire last trade/source bar, reset activity to zero,
    do not split an observation or carry overshoot into the next bar.
    Discard the unfinished terminal bar.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Activity threshold must be finite and positive.")
    increments = x[activity].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(increments)) or np.any(increments < 0):
        raise ValueError("Activity increments must be finite and nonnegative.")
    cumulative = np.cumsum(increments, dtype=np.float64)
    if not np.all(np.isfinite(cumulative)):
        raise ValueError("Cumulative activity overflows.")
    ends = []
    pos = 0
    previous_total = 0.0
    while pos < len(cumulative):
        target = previous_total + threshold
        # Find the first COMPLETE source observation reaching the threshold.
        end = max(pos, int(np.searchsorted(cumulative, target, side="left")))
        if end >= len(cumulative):
            break
        ends.append(end)
        previous_total = cumulative[end]
        pos = end + 1
    return x["close"].iloc[ends].copy()


def _complete_edges(start, end, frequency: str) -> pd.DatetimeIndex:
    edges = pd.date_range(start=start.normalize(), end=end, freq=frequency)
    return edges[edges >= start]


def _diagnostics(bars: pd.Series, start, end, *, week_edges=None, month_edges=None) -> dict[str, float]:
    """Compute agreed metrics. Raise if mathematically undefined."""
    values = bars.to_numpy(dtype=np.float64)
    if len(values) < 13:
        raise ValueError("At least 13 bar closes are needed for lag-10 autocorrelation.")
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Bar closes must be finite and strictly positive.")
    returns = np.diff(np.log(values))
    return_idx = bars.index[1:]

    # Include weeks with no bars; use full UTC (Monday, Monday] weeks.
    if week_edges is None:
        week_edges = _complete_edges(start, end, "W-MON")
    if len(week_edges) < 3:
        raise ValueError("At least two complete evaluation weeks are required.")
    positions = bars.index.searchsorted(week_edges, side="right")
    weekly_counts = np.diff(positions).astype(float)
    if weekly_counts.mean() <= 0:
        raise ValueError("No bars in complete evaluation weeks.")
    weekly_cv = weekly_counts.std(ddof=0) / weekly_counts.mean()

    correlations = []
    for lag in range(1, 11):
        a, b = returns[:-lag], returns[lag:]
        a = a - a.mean()
        b = b - b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator <= 0 or not np.isfinite(denominator):
            raise ValueError(f"Autocorrelation at lag {lag} is undefined.")
        correlations.append(min(1.0, abs(float(np.dot(a, b) / denominator))))

    # Full UTC calendar months (start, end], by return-ending timestamp.
    if month_edges is None:
        month_edges = _complete_edges(start, end, "MS")
    if len(month_edges) < 3:
        raise ValueError("At least two complete evaluation months are required.")
    bounds = return_idx.searchsorted(month_edges, side="right")
    variances = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left < 2:
            raise ValueError("A complete evaluation month has fewer than two returns.")
        variances.append(float(np.var(returns[left:right], ddof=1)))
    variance_variation = float(np.var(variances, ddof=1))

    centered = returns - returns.mean()
    sd = np.sqrt(np.mean(centered * centered))
    if sd <= 0 or not np.isfinite(sd):
        raise ValueError("Jarque-Bera is undefined for zero variance.")
    standardized = centered / sd
    skewness = np.mean(standardized ** 3)
    excess_kurtosis = np.mean(standardized ** 4) - 3.0
    jb_per_n = (skewness ** 2 + excess_kurtosis ** 2 / 4.0) / 6.0
    result = {
        "weekly_count_cv": float(weekly_cv),
        "mean_abs_autocorr": float(np.mean(correlations)),
        "monthly_variance_variation": variance_variation,
        "jb_per_observation": float(jb_per_n),
    }
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("A diagnostic is non-finite.")
    return result


def pareto_rank(metrics: pd.DataFrame) -> pd.DataFrame:
    """Rank valid methods by iterative Pareto fronts and fixed preference.

    Input index: distinct method names from PREFERENCE. Each row must have
    finite values for all four METRICS. No scaling or weighted score used.
    Equal vectors are non-dominating; the preference resolves their order.
    """
    if not metrics.index.is_unique or not set(metrics.index).issubset(PREFERENCE):
        raise ValueError("Use unique sampling-method names as the index.")
    if metrics.empty:
        raise ValueError("No valid methods to rank.")
    vectors = metrics.loc[:, METRICS].to_numpy(dtype=float)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Pareto ranking requires finite diagnostics.")
    names = list(metrics.index)
    remaining = set(range(len(names)))
    layers = {}
    front = 0
    while remaining:
        front += 1
        nondominated = [
            i for i in remaining
            if not any(
                np.all(vectors[j] <= vectors[i]) and np.any(vectors[j] < vectors[i])
                for j in remaining if j != i
            )
        ]
        for i in nondominated:
            layers[names[i]] = front
        remaining.difference_update(nondominated)
    ordered = sorted(names, key=lambda n: (layers[n], PREFERENCE.index(n)))
    result = metrics.loc[ordered].copy()
    result.insert(0, "rank", range(1, len(result) + 1))
    result.insert(1, "pareto_front", [layers[n] for n in ordered])
    result.insert(2, "selected", [i == 0 for i in range(len(result))])
    return result


def _frequency_step(frequency: str) -> pd.Timedelta:
    """Reference bars divide a UTC day or span complete UTC days."""
    try:
        offset = pd.tseries.frequencies.to_offset(frequency)
        step = pd.Timedelta(offset.nanos, unit="ns")
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("frequency must be fixed, e.g. '5min', '4h', '1d'.") from exc
    if step.value <= 0 or (DAY_NS % step.value != 0 and step.value % DAY_NS != 0):
        raise ValueError("Reference frequency must divide a UTC day or span whole UTC days.")
    return step


def _daily_ids(index: pd.DatetimeIndex, history_start: pd.Timestamp) -> np.ndarray:
    """UTC buckets (midnight, next midnight], for close availability times."""
    return ((index.as_unit("ns").asi8 - history_start.value - 1) // DAY_NS)


def _daily_reference_counts(
    index: pd.DatetimeIndex,
    daily_ids: np.ndarray,
    days: int,
    step: pd.Timedelta,
) -> np.ndarray:
    """Count distinct nonempty right-closed reference bins per UTC day."""
    # Count completed nonempty bins on their scheduled closing day.
    # This agrees with the previous method for sub-day frequencies.
    timestamps = index.as_unit("ns").asi8
    bins = (timestamps - 1) // step.value
    first = np.empty(len(bins), dtype=bool)
    first[0] = True
    first[1:] = bins[1:] != bins[:-1]
    bar_ends = (bins[first] + 1) * step.value
    origin_day = (timestamps[0] - 1) // DAY_NS - daily_ids[0]
    close_days = (bar_ends - 1) // DAY_NS - origin_day
    valid = (close_days >= 0) & (close_days < days)
    return np.bincount(close_days[valid], minlength=days).astype(np.float64)


def _rolling_previous_sum(values: np.ndarray, days: int) -> np.ndarray:
    """At day d, sum ONLY days d-days through d-1, not day d."""
    return pd.Series(values).rolling(days, min_periods=days).sum().shift(1).to_numpy()


def _adaptive_thresholds(
    prior_activity: np.ndarray, prior_count: np.ndarray, method: str
) -> np.ndarray:
    thresholds = np.full(len(prior_activity), np.nan, dtype=float)
    np.divide(
        prior_activity, prior_count, out=thresholds,
        where=np.isfinite(prior_count) & (prior_count > 0),
    )
    thresholds[~np.isfinite(thresholds) | (thresholds <= 0)] = np.nan
    if method == "tick":
        thresholds = np.ceil(thresholds)
    return thresholds


def adaptive_activity_bars(
    x: pd.DataFrame,
    activity: str,
    day_ids: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[pd.Series, np.ndarray]:
    """Return closes and the threshold used for each completed activity bar.

    The threshold is chosen from the starting constituent's UTC day,
    based entirely on earlier completed days. It does NOT change even if
    the bar crosses midnight. Whole constituents are included; excess
    activity and an incomplete final bar are not carried forward.
    """
    if len(day_ids) != len(x):
        raise ValueError("day_ids must align with the data.")
    if len(x) and (np.min(day_ids) < 0 or np.max(day_ids) >= len(thresholds)):
        raise ValueError("Day index falls outside the threshold schedule.")
    increments = x[activity].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(increments)) or np.any(increments < 0):
        raise ValueError("Activity increments must be finite and nonnegative.")
    cumulative = np.cumsum(increments, dtype=np.float64)
    if not np.all(np.isfinite(cumulative)):
        raise ValueError("Cumulative activity overflows.")
    ends, used = [], []
    pos, previous_total = 0, 0.0
    while pos < len(cumulative):
        threshold = thresholds[day_ids[pos]]
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("No positive trailing activity threshold when a bar begins.")
        target = previous_total + threshold
        # An epsilon compensates for accumulated floating-point rounding only.
        # Tick counts are integers; ordinary BTC trade values are floats.
        if activity != "tick":
            target = np.nextafter(target, -np.inf)
        end = max(pos, int(np.searchsorted(cumulative, target, side="left")))
        if end >= len(cumulative):
            break
        ends.append(end)
        used.append(threshold)
        previous_total = cumulative[end]
        pos = end + 1
    return x["close"].iloc[ends].copy(), np.asarray(used, dtype=np.float64)


def _rank_frequency(
    evaluation: pd.DataFrame,
    history_index: pd.DatetimeIndex,
    history_days: np.ndarray,
    evaluation_days: np.ndarray,
    prior_activity: dict[str, np.ndarray],
    unavailable: dict[str, str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    frequency: str,
    step: pd.Timedelta,
    source: str,
    native_spacing: float,
    adaptive_days: int,
    days: int,
    return_bars: bool = False,
    *, history=None, history_start=None, time_builder=None,
) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    # 1 minute is time-only in the agreed grid, even with raw trades.
    # A source candle cannot be subdivided into smaller activity bars.
    time_only = step <= pd.Timedelta(minutes=1) or (
        source == "bars" and step.value <= native_spacing
    )
    methods = ("time",) if time_only else PREFERENCE
    too_fine = source == "bars" and step.value < native_spacing
    full_time = None
    if not too_fine and time_builder is not None:
        full_time = time_builder(history, frequency)
        if (not isinstance(full_time, pd.Series)
            or not isinstance(full_time.index, pd.DatetimeIndex)
            or full_time.index.tz is None or full_time.index.has_duplicates
            or not full_time.index.is_monotonic_increasing
            or (full_time.index <= history_start).any()
            or (full_time.index > end).any()
            or (full_time.index.as_unit("ns").asi8 % step.value != 0).any()
            or not np.isfinite(full_time.to_numpy(dtype=float)).all()
            or (full_time <= 0).any()):
            raise ValueError("Invalid completed time bars returned by time_builder.")
        time_bars = full_time.loc[(full_time.index > start) & (full_time.index <= end)]
    else:
        time_bars = None if too_fine else _time_bars(evaluation, frequency)
    if time_bars is not None:
        time_bars = time_bars.loc[time_bars.index <= end]
    time_count = len(time_bars) if time_bars is not None else 0
    prior_count = None
    if not time_only and not too_fine and prior_activity:
        if full_time is None:
            daily_count = _daily_reference_counts(history_index, history_days, days, step)
        else:
            ids = _daily_ids(full_time.index, history_start)
            daily_count = np.bincount(ids, minlength=days).astype(float)
        prior_count = _rolling_previous_sum(daily_count, adaptive_days)

    rows = []
    series_by_method = {}
    for method in methods:
        construction = "time" if method == "time" else (
            "trade-level" if source == "trades" else "approximate-from-candles"
        )
        row = dict(method=method, threshold=np.nan, bars=0,
                   bar_ratio_to_time=np.nan, construction=construction,
                   status="unavailable", reason="")
        if too_fine:
            row["reason"] = "Reference frequency is finer than the source candle spacing."
        elif method in unavailable:
            row["reason"] = unavailable[method]
        else:
            try:
                if method == "time":
                    bars = time_bars
                else:
                    thresholds = _adaptive_thresholds(
                        prior_activity[method], prior_count, method
                    )
                    bars, used = adaptive_activity_bars(
                        evaluation, method, evaluation_days, thresholds
                    )
                    if len(used):
                        row["threshold"] = float(np.median(used))
                row["bars"] = len(bars)
                if time_count:
                    row["bar_ratio_to_time"] = len(bars) / time_count
                row.update(_diagnostics(bars, start, end))
                row["status"] = "ok"
                if return_bars:
                    series_by_method[method] = bars
            except ValueError as exc:
                row["reason"] = str(exc)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")
    for metric in METRICS:
        if metric not in table:
            table[metric] = np.nan
    valid = table[table["status"] == "ok"]
    winner_bars = None
    if not valid.empty:
        ranked = pareto_rank(valid)
        if return_bars:
            winner_bars = series_by_method[ranked.index[0]]
        invalid = table[table["status"] != "ok"].copy()
        invalid["rank"] = pd.NA
        invalid["pareto_front"] = pd.NA
        invalid["selected"] = False
        result = pd.concat([ranked, invalid], axis=0)
    else:
        result = table.copy()
        result["rank"] = pd.NA
        result["pareto_front"] = pd.NA
        result["selected"] = False
    result = result.reset_index()
    result.insert(0, "frequency", frequency)
    result["rank"] = result["rank"].astype("Int64")
    result["pareto_front"] = result["pareto_front"].astype("Int64")
    return result[["frequency", "rank", "method", "pareto_front", "selected",
                   *METRICS, "bars", "bar_ratio_to_time", "threshold",
                   "construction", "status", "reason"]], winner_bars


def rank_sampling(
    data: pd.DataFrame,
    frequency: Optional[str] = None,
    *,
    frequencies: Optional[tuple[str, ...]] = None,
    source: str = "bars",
    timestamp_col: str = "timestamp",
    timestamp_unit: Optional[str] = None,
    price_col: Optional[str] = None,
    volume_col: Optional[str] = None,
    dollar_col: str = "quote_volume",
    tick_col: str = "trade_count",
    training_end=None,
    calibration_fraction: float = 0.20,
    adaptive_days: int = 30,
    return_bars: bool = False,
    time_builder=None,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Rank sampling methods independently at each reference frequency.

    Default: 1min / 5min / 15min / 1h / 4h. Supply frequency="4h" to use
    only that group, or frequencies=(...) for a predefined grid.
    The original 20% calibration separation is retained, now as an initial
    history interval; at least adaptive_days full UTC days are also needed.
    All groups share precisely the same evaluation interval.

    'threshold' = median threshold of completed bars, not a fixed threshold.
    'bar_ratio_to_time' = actual number of method bars / reference time bars;
    not a fifth ranking metric. 'selected' is per frequency, not per dataset.
    attrs['selected_methods'] maps reference frequency -> selected method
    or None. There is deliberately no winner across frequencies.

    Optional time_builder(history, frequency) returns positive completed close
    Series on the fixed UTC grid, using only the supplied history prefix.
    The same valid reference bars determine trailing activity thresholds.
    The default (None) retains the original nonempty-bin behavior exactly.

    With return_bars=True, also return {frequency: selected close Series}
    on the evaluation interval for downstream research. That does NOT add
    warm-up bars for a strategy's own lookback.
    """
    if not 0 <= calibration_fraction < 1:
        raise ValueError("calibration_fraction must be at least zero and below one.")
    if isinstance(adaptive_days, bool) or not isinstance(adaptive_days, (int, np.integer)) or adaptive_days < 1:
        raise ValueError("adaptive_days must be a positive integer.")
    if frequency is not None and frequencies is not None:
        raise ValueError("Provide either frequency or frequencies, not both.")
    if isinstance(frequencies, str):
        raise ValueError("frequencies must be a sequence, not a single string.")
    grid = (frequency,) if frequency is not None else (
        tuple(frequencies) if frequencies is not None else DEFAULT_FREQUENCIES
    )
    if not grid:
        raise ValueError("At least one reference frequency is required.")
    steps = [_frequency_step(f) for f in grid]
    if len({s.value for s in steps}) != len(steps):
        raise ValueError("Reference frequencies must be distinct.")
    x, unavailable = _prepare(
        data, source, timestamp_col, timestamp_unit, training_end,
        price_col, volume_col, dollar_col, tick_col
    )
    native_spacing = (
        float(np.median(np.diff(x.index.as_unit("ns").asi8)))
        if source == "bars" else 0.0
    )

    # Exclude incomplete boundary calendar days. With minute CLOSE timestamps
    # the row exactly at midnight belongs to the UTC day that just ended.
    history_start = x.index[0].ceil("D")
    end = x.index[-1].floor("D")
    if end <= history_start:
        raise ValueError("No complete UTC calendar days in training data.")
    days = int((end - history_start) / pd.Timedelta(days=1))
    evaluation_start = max(
        (history_start + (end-history_start)*calibration_fraction).ceil("D"),
        history_start + pd.Timedelta(days=adaptive_days),
    )
    if evaluation_start >= end:
        raise ValueError("Insufficient training history for adaptive thresholds and evaluation.")
    a = x.index.searchsorted(history_start, side="right")
    b = x.index.searchsorted(evaluation_start, side="right")
    c = x.index.searchsorted(end, side="right")
    history = x.iloc[a:c]
    evaluation = x.iloc[b:c]
    if history.empty or evaluation.empty:
        raise ValueError("No data in complete training/evaluation days.")
    history_days = _daily_ids(history.index, history_start)
    evaluation_days = history_days[b-a:]
    prior_activity = {
        method: _rolling_previous_sum(
            np.bincount(history_days, weights=history[method].to_numpy(dtype=float), minlength=days),
            adaptive_days
        )
        for method in ("dollar", "volume", "tick") if method in history
    }

    groups = []
    selected_methods = {}
    selected_bars = {}
    for f, step in zip(grid, steps):
        ranking, winner_bars = _rank_frequency(
            evaluation, history.index, history_days, evaluation_days, prior_activity,
            unavailable, evaluation_start, end, f, step, source, native_spacing,
            adaptive_days, days, return_bars, history=history,
            history_start=history_start, time_builder=time_builder
        )
        groups.append(ranking)
        winners = ranking.loc[ranking.selected, "method"]
        selected_methods[f] = str(winners.iloc[0]) if len(winners) else None
        if winner_bars is not None:
            selected_bars[f] = winner_bars
    result = pd.concat(groups, ignore_index=True)
    if not result.selected.any():
        reasons = "; ".join(f"{r.frequency}/{r.method}: {r.reason}" for r in result.itertuples())
        raise ValueError("No sampling method has defined diagnostics: " + reasons)
    result.attrs = dict(
        selected_methods=selected_methods,
        ranked_methods=int((result.status == "ok").sum()),
        reference_frequencies=tuple(grid),
        adaptive_days=adaptive_days,
        calibration_fraction=calibration_fraction,
        calibration_start=history_start.isoformat(),
        calibration_end=evaluation_start.isoformat(),
        evaluation_end=end.isoformat(),
    )
    if len(grid) == 1:  # backwards-compatible convenience for single frequency
        result.attrs["reference_frequency"] = grid[0]
        result.attrs["selected_method"] = selected_methods[grid[0]]
    return (result, selected_bars) if return_bars else result
