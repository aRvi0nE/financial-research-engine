"""Development-only NQ directional screen; same parameters and engine as BTC."""
from pathlib import Path
import argparse
import importlib.metadata
import pandas as pd

from research.general.signal_study import load_training, run_signal_study
from strategies.intraday_trend import BASE_PERIODS, ORIGINAL
from strategies.intraday_trend_nasdaq import study_spec, cash_schedule, session_anchors
from run_intraday_trend import plots

# Frozen from the NQ construction summary before predictive results.
DEFAULT_CUTOFF = "2023-07-28T06:50:24Z"
DEFAULT_DATA = "~/nasdaq_continuous/NQ/NQ_1m.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    minute, cutoff = load_training(Path(args.data).expanduser(), cutoff=args.cutoff,
                                   fields=("open", "high", "low", "close"))
    if ((minute.high < minute[["open","close"]].max(axis=1)) |
        (minute.low > minute[["open","close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC candles.")
    schedule = cash_schedule(minute.index)
    days, opens, prior = session_anchors(minute, schedule)
    print(f"NQ training: {minute.index[0]} to {minute.index[-1]} | "
          f"exclusive cutoff {cutoff}", flush=True)
    print(f"{len(minute):,} observed minutes | {len(schedule):,} scheduled cash sessions | "
          f"{len(days):,} regular sessions | {(pd.isna(opens)|pd.isna(prior)).sum()} "
          "regular sessions missing current open or prior scheduled close", flush=True)
    spec = study_spec()
    out, tests, plateaus = run_signal_study(
        minute, spec, output_dir=args.output_dir, metadata={
            "source": str(Path(args.data).expanduser()),
            "training_start": str(minute.index[0]),
            "training_end": str(minute.index[-1]),
            "exclusive_cutoff": str(cutoff),
            "holdout_analysed": False,
            "calendar": "pandas_market_calendars NYSE (US cash-equity proxy)",
            "calendar_version": importlib.metadata.version("pandas_market_calendars"),
            "scheduled_sessions": len(schedule),
            "regular_sessions": len(days),
            "short_or_nonstandard_sessions": len(schedule)-len(days),
            "regular_sessions_missing_open_or_prior_close": int(
                (pd.isna(opens)|pd.isna(prior)).sum()),
            "base_periods": dict(zip(("ema", "breakout", "er"), BASE_PERIODS)),
            "session": "09:30–16:00 America/New_York, standard sessions only",
            "entry_window": "09:40–15:00 NY inclusive",
            "latest_target": "15:55 NY inclusive",
            "noise": "prior full regular cash sessions; actual previous scheduled cash-close anchor",
            "trend_history": "all available NQ completed time bars; missing bars remain unavailable",
        })
    # Reuse the exact original grid plots and reference reporting.
    original = tests.loc[tests.representation.eq("5min")]
    for field, value in ORIGINAL.items():
        original = original.loc[original[field].eq(value)]
    print("\nOriginal parameters (reference only):")
    print(original[["future_window","bullish_count","bearish_count","bullish_mean_pct",
                    "bearish_mean_pct","effect_pct","adjusted_p","significant_positive"]]
          .to_string(index=False))
    original.to_csv(out/"original_parameters.csv", index=False)
    plots(out, tests, plateaus, spec)
    schedule.to_csv(out/"cash_schedule.csv", index_label="session_date")


if __name__ == "__main__":
    main()
