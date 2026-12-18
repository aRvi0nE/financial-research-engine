"""Load completed minute candles and split chronologically before research."""
from pathlib import Path

import pandas as pd


def load_data(source, *, timestamp_unit=None):
    """Read CSV (or single-CSV ZIP), or accept a DataFrame.

    Canonical format: timestamp (availability time, UTC), close.
    Optional actual volume, quote_volume, trade_count. Recognize the BTC
    minute downloader's open_time_us and activity column names.
    """
    data = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(Path(source))
    aliases = {"quote_asset_volume": "quote_volume", "number_of_trades": "trade_count"}
    data = data.rename(columns={old: new for old, new in aliases.items() if new not in data})
    if not data.columns.is_unique or data.empty:
        raise ValueError("Input must contain data and unique column names.")
    if "close" not in data:
        raise ValueError("Input must contain a 'close' column.")
    if "timestamp" in data:
        if pd.api.types.is_numeric_dtype(data["timestamp"]) and timestamp_unit is None:
            raise ValueError("Numeric timestamp: specify timestamp_unit ('s', 'ms', 'us', or 'ns').")
        data["timestamp"] = pd.to_datetime(
            data["timestamp"], utc=True, unit=timestamp_unit, errors="raise"
        )
    elif "open_time_us" in data:
        # Same completed-minute timestamp as the original BTC main.py.
        data["timestamp"] = (
            pd.to_datetime(data["open_time_us"], unit="us", utc=True, errors="raise")
            + pd.Timedelta(minutes=1)
        )
    else:
        raise ValueError("Supply a completed UTC 'timestamp' column or BTC minute 'open_time_us'.")
    if data["timestamp"].isna().any():
        raise ValueError("Input contains missing timestamps.")
    if data["timestamp"].duplicated().any():
        raise ValueError("Input contains duplicate timestamps; resolve them before research.")
    return data.sort_values("timestamp", kind="stable").reset_index(drop=True)


def split_dataset(data, *, cutoff=None):
    """The first 80% of elapsed calendar time is training; the rest is holdout.

    An explicitly supplied cutoff allows the exact same split to be reused
    when additional history is appended.
    """
    times = data["timestamp"]
    if cutoff is None:
        cutoff = times.min() + (times.max() - times.min()) * 0.8
    else:
        cutoff = pd.to_datetime(cutoff, utc=True, errors="raise")
    train = data.loc[times < cutoff].copy().reset_index(drop=True)
    test = data.loc[times >= cutoff].copy().reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Training or test partition is empty.")
    return train, test, cutoff
