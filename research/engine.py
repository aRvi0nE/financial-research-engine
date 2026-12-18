"""One entry point for the frozen training-only predictive-power pipeline."""
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from research import cusum, predictive_power, sampling, signals
from research.data import load_data, split_dataset
from research.plotting import plot_results
from strategies.donchian import donchian_signal

# These are method settings, not parameters to tune per asset.
METHOD_VERSION = "1.0"
CALIBRATION_FRACTION = 0.20
ADAPTIVE_DAYS = 30
CUSUM_SPAN = 100
CUSUM_THRESHOLD = 1.0
HORIZONS = (1, 7, 30, 90)
N_BOOT = 4999
RANDOM_STATE = 42
ALPHA = 0.05


def run_research(data, strategy, parameters, *, output_dir="results",
                 cutoff=None, timestamp_unit=None, save_splits=True):
    """Run on training data only; return the directory containing the results.

    strategy(close: pd.Series, parameter) -> pd.Series of +1/-1/NaN,
    on the same UTC completed-bar index. No future information is allowed.
    parameters is the complete family to be tested together.
    """
    if not callable(strategy):
        raise ValueError("strategy must be a callable: strategy(close, parameter).")
    if isinstance(parameters, (str, bytes)):
        raise ValueError("Pass a list or tuple of parameters, not a string.")
    parameters = tuple(parameters)
    if not parameters or len(set(map(str, parameters))) != len(parameters):
        raise ValueError("Provide a nonempty list of distinct parameters.")

    print("[1/5] Load data and reserve test partition", flush=True)
    original = load_data(data, timestamp_unit=timestamp_unit)
    train, test, boundary = split_dataset(original, cutoff=cutoff)
    del original
    source_name = "dataframe" if isinstance(data, pd.DataFrame) else Path(data).name
    strategy_name = getattr(strategy, "__name__", type(strategy).__name__)
    run_dir = Path(output_dir) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    test_info = {"rows": len(test), "start": test.timestamp.iloc[0].isoformat(),
                 "end": test.timestamp.iloc[-1].isoformat()}
    if save_splits:
        train.to_csv(run_dir / "train.csv", index=False)
        test.to_csv(run_dir / "test.csv", index=False)
    del test  # No test prices or signals enter any subsequent step.
    print(f"      Training rows: {len(train):,}; holdout rows: {test_info['rows']:,}", flush=True)

    print("[2/5] Rank sampling methods at the five reference frequencies", flush=True)
    ranking, sampled_bars = sampling.rank_sampling(
        train, frequencies=sampling.DEFAULT_FREQUENCIES,
        calibration_fraction=CALIBRATION_FRACTION, adaptive_days=ADAPTIVE_DAYS,
        return_bars=True
    )
    ranking.to_csv(run_dir / "sampling_ranking.csv", index=False)
    print("     ", ranking.attrs["selected_methods"], flush=True)
    missing = [frequency for frequency, method in ranking.attrs["selected_methods"].items() if method is None]
    if missing:
        print("      Unavailable reference frequencies:", ", ".join(missing), flush=True)

    print("[3/5] Generate the common volatility-based CUSUM events", flush=True)
    events = cusum.generate_events(
        train, span=CUSUM_SPAN, threshold=CUSUM_THRESHOLD,
        start=ranking.attrs["calibration_end"],
        end=ranking.attrs["evaluation_end"]
    )
    print(f"      CUSUM events: {len(events):,}", flush=True)

    print("[4/5] Calculate all strategy configurations at the event times", flush=True)
    X, aligned_events = signals.build_feature_matrix(
        sampled_bars, events, strategy=strategy, parameters=parameters
    )
    del sampled_bars
    print(f"      Common events after signal warm-up: {len(X):,}", flush=True)

    print("[5/5] Test all configurations and horizons together", flush=True)
    results, tested_events = predictive_power.run_test(
        train, X, horizons=HORIZONS, n_boot=N_BOOT, random_state=RANDOM_STATE,
        return_events=True
    )
    # Export precisely the common event sample actually used in the test.
    X.loc[tested_events].to_csv(run_dir / "features.csv")
    aligned_events.loc[tested_events].to_csv(run_dir / "events.csv", index=False)
    results.to_csv(run_dir / "predictive_power_results.csv", index=False)

    plot_results(results, parameters, run_dir,
                 duration_parameters=strategy is donchian_signal, alpha=ALPHA)
    summary = {
        "method_version": METHOD_VERSION,
        "input": source_name,
        "strategy": strategy_name,
        "parameters": list(map(str, parameters)),
        "training": {
            "rows": len(train), "start": train.timestamp.iloc[0].isoformat(),
            "end": train.timestamp.iloc[-1].isoformat(),
            "exclusive_cutoff": boundary.isoformat(),
        },
        "holdout": {**test_info, "analysed": False, "saved": save_splits},
        "sampling": ranking.attrs,
        "cusum_span": CUSUM_SPAN,
        "cusum_threshold": CUSUM_THRESHOLD,
        "cusum_events": len(events),
        "events_after_signal_warmup": len(X),
        "return_horizon_days": list(HORIZONS),
        **results.attrs,
        "alpha": ALPHA,
        "training_predictive_power": "PASS" if results.attrs["family_p"] < ALPHA else "FAIL",
        "significant_comparisons": int((results["adjusted_p"] < ALPHA).sum()),
        "final_strategy_acceptance": "NOT TESTED",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nTraining predictive-power screen: {summary['training_predictive_power']}", flush=True)
    print(f"Family p-value: {summary['family_p']:.6g}")
    print(f"Observations: {summary['observations']:,}; comparisons: {summary['comparisons']:,}")
    print("Test partition: not analysed.")
    print("Results:", run_dir.resolve())
    return run_dir
