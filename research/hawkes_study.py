"""Standalone development-only volatility prediction study."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research import cusum
from research.data import load_data
from research.general.association import test_associations
from research.general.protocol import CUSUM_SPAN, CUSUM_THRESHOLD, N_BOOT, RANDOM_STATE, ALPHA
from research.volatility_targets import relative_realized_volatility, HORIZONS, BASELINE_DAYS
from strategies.hawkes_volatility import (
    FREQUENCIES, ATR_DAYS, HALF_LIVES, MIN_ATR_COVERAGE,
    WARMUP_HALF_LIVES, time_bars, normalized_range, hawkes, parameter_grid,
)

# Fixed before seeing results. Calendar days, not candles or CUSUM events.
BLOCK_DAYS = 2 * max(max(ATR_DAYS), BASELINE_DAYS,
                     max(pd.Timedelta(h).days for h in HORIZONS),
                     max(pd.Timedelta(h).days for h in HALF_LIVES))
DEFAULT_SOURCE = "results/20261218T013640_689659Z"


def _load_training(source, cutoff=None, timestamp_unit=None):
    source = Path(source)
    if source.is_dir():
        info = json.loads((source / "summary.json").read_text())["training"]
        boundary = pd.Timestamp(info["exclusive_cutoff"]).tz_convert("UTC")
        if cutoff is not None and pd.to_datetime(cutoff, utc=True) != boundary:
            raise ValueError("Cutoff does not match the saved training partition.")
        input_file = source / "train.csv"
    else:
        info = None
        if cutoff is None:
            raise ValueError("For a raw CSV, supply --cutoff from the original split summary.json.")
        boundary = pd.to_datetime(cutoff, utc=True)
        input_file = source

    # Read only required columns. Never open the saved test file.
    columns = {"timestamp", "open_time_us", "high", "low", "close"}
    raw = pd.read_csv(input_file, usecols=lambda c: c in columns)
    if not {"high", "low", "close"} <= set(raw.columns):
        raise ValueError("Need real high, low and close columns. If train.csv lacks OHLC, "
                         "use the original minute CSV with --data and the original --cutoff.")
    frame = load_data(raw, timestamp_unit=timestamp_unit)
    del raw
    if info is not None:
        if (len(frame) != int(info["rows"])
                or frame.timestamp.iloc[0] != pd.to_datetime(info["start"], utc=True)
                or frame.timestamp.iloc[-1] != pd.to_datetime(info["end"], utc=True)
                or (frame.timestamp >= boundary).any()):
            raise ValueError("Saved training data do not match the recorded split.")
    else:
        frame = frame.loc[frame.timestamp < boundary].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No training rows before the cutoff.")
    idx = pd.DatetimeIndex(frame.timestamp, name="timestamp")
    if not (idx == idx.floor("min")).all():
        raise ValueError("Expected timestamps at completed minute boundaries.")
    minute = frame[["high", "low", "close"]].apply(pd.to_numeric, errors="raise")
    minute.index = idx
    if (not np.isfinite(minute.to_numpy(dtype=float)).all()
            or (minute <= 0).any().any()
            or (minute.high < minute.close).any()
            or (minute.low > minute.close).any()):
        raise ValueError("Training OHLC must be finite, positive, and low <= close <= high.")
    return minute.astype(float), boundary


def _sample(series, event_index):
    positions = series.index.searchsorted(event_index, side="right") - 1
    result = np.full(len(event_index), np.nan)
    ok = positions >= 0
    result[ok] = series.to_numpy(dtype=float)[positions[ok]]
    return result


def _predictors(minute, event_index):
    data = {}
    controls = {}
    configurations = []
    grid = parameter_grid()
    for freq in FREQUENCIES:
        print(f"  Building {freq} candles and volatility signals...", flush=True)
        bars = time_bars(minute, freq)
        for atr in ATR_DAYS:
            r = normalized_range(bars, freq, atr)
            raw = f"range|{freq}|{atr}d"
            data[raw] = _sample(r, event_index)
            for f, a, half_life in grid:
                if f != freq or a != atr:
                    continue
                name = f"hawkes|{freq}|{atr}d|{half_life}"
                data[name] = _sample(hawkes(r, freq, half_life), event_index)
                controls[name] = raw
                configurations.append((name, raw, freq, atr, half_life))
        del bars
    return pd.DataFrame(data, index=event_index), controls, configurations


def _report(tests, configurations):
    indexed = tests.set_index(["predictor", "target", "model"])
    rows = []
    for name, raw, freq, atr, half_life in configurations:
        for horizon in HORIZONS:
            h = indexed.loc[(name, horizon, "marginal")]
            r = indexed.loc[(raw, horizon, "marginal")]
            u = indexed.loc[(name, horizon, "incremental")]
            rows.append(dict(
                candle=freq, atr_days=atr, half_life=half_life,
                future_window=horizon,
                hawkes_effect=h.effect_per_sd, hawkes_p=h.adjusted_p,
                hawkes_status=h.status,
                raw_range_effect=r.effect_per_sd, raw_range_p=r.adjusted_p,
                raw_range_status=r.status,
                incremental_effect=u.effect_per_sd, incremental_p=u.adjusted_p,
                incremental_status=u.status,
                hawkes_significant=bool(h.significant_positive),
                adds_information=bool(h.significant_positive and u.significant_positive),
            ))
    return pd.DataFrame(rows)


def run_study(source=DEFAULT_SOURCE, *, cutoff=None, timestamp_unit=None,
              output_dir="results"):
    print("[1/4] Load original training partition", flush=True)
    observed, boundary = _load_training(source, cutoff, timestamp_unit)
    training = dict(rows=len(observed), start=observed.index[0].isoformat(),
                    end=observed.index[-1].isoformat(), exclusive_cutoff=boundary.isoformat())
    print("[2/4] Generate common CUSUM observations and volatility targets", flush=True)
    events = cusum.generate_events(observed.close, span=CUSUM_SPAN, threshold=CUSUM_THRESHOLD)
    if events.empty:
        raise ValueError("No CUSUM events; cannot test predictive power.")
    index = pd.DatetimeIndex(events.timestamp, name="timestamp")
    minute = observed.reindex(pd.date_range(observed.index[0], observed.index[-1],
                                           freq="1min", name="timestamp"))
    del observed
    y = relative_realized_volatility(minute.close, index)
    print(f"  CUSUM events: {len(index):,}", flush=True)
    print("[3/4] Calculate normalized range and Hawkes predictors", flush=True)
    x, controls, configurations = _predictors(minute, index)
    del minute
    target_ok = np.isfinite(y.to_numpy()).all(axis=1)
    predictor_ok = np.isfinite(x.to_numpy()).all(axis=1)
    keep = target_ok & predictor_ok
    if not keep.any():
        raise ValueError("No common complete events. Check data gaps and available history; "
                         "no hypotheses have been tested.")
    counts = dict(cusum_events=len(index), complete_targets=int(target_ok.sum()),
                  complete_predictors=int(predictor_ok.sum()), common_events=int(keep.sum()))
    x = x.loc[keep]
    y = y.loc[keep]
    events = events.loc[keep]
    planned = (len(x.columns) + len(controls)) * len(y.columns)
    print(f"[4/4] Testing {planned:,} associations on {len(x):,} common events "
          f"using {BLOCK_DAYS}-day blocks", flush=True)
    tests = test_associations(x, y, controls=controls, block_days=BLOCK_DAYS,
                              n_boot=N_BOOT, random_state=RANDOM_STATE, alpha=ALPHA)
    report = _report(tests, configurations)
    folder = Path(output_dir) / ("hawkes_volatility_" +
                                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    folder.mkdir(parents=True, exist_ok=False)
    report.to_csv(folder / "predictive_power.csv", index=False)
    tests.to_csv(folder / "all_tests.csv", index=False)
    x.to_csv(folder / "predictors.csv")
    y.to_csv(folder / "targets.csv")
    events.to_csv(folder / "events.csv", index=False)
    significant = report.loc[report.hawkes_significant]
    adds = report.loc[report.adds_information]
    summary = dict(
        training=training, source=str(source), holdout_analysed=False,
        candle_sizes=list(FREQUENCIES), atr_days=list(ATR_DAYS), half_lives=list(HALF_LIVES),
        horizons=list(HORIZONS), past_volatility_days=BASELINE_DAYS,
        cusum_span=CUSUM_SPAN, cusum_threshold=CUSUM_THRESHOLD,
        min_atr_coverage=MIN_ATR_COVERAGE, warmup_half_lives=WARMUP_HALF_LIVES,
        hawkes_configurations=len(configurations), raw_range_configurations=len(x.columns)-len(controls),
        **counts, **tests.attrs,
        first_common_event=x.index[0].isoformat(), last_common_event=x.index[-1].isoformat(),
        significant_hawkes_horizons=len(significant),
        significant_hawkes_horizons_with_added_information=len(adds),
        verdict="EVIDENCE_OF_ADDED_PREDICTIVE_INFORMATION" if len(adds) else
                ("NO_SUFFICIENT_EVIDENCE" if tests.attrs["tested_comparisons"] else "NOT_TESTABLE"),
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    from research.hawkes_plateaus import analyse_plateaus
    analyse_plateaus(folder)
    print(f"  Hawkes significant: {len(significant)}/{len(report)}")
    print(f"  Hawkes significant AND adds information beyond raw range: {len(adds)}/{len(report)}")
    print(f"  {summary['verdict']}")
    print("  Holdout not analysed.")
    print("Results:", folder.resolve(), flush=True)
    return folder
