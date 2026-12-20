#!/usr/bin/env python3
"""Build forward-ratio-adjusted Nasdaq futures research bars from raw NT8 parquet.

Run with the same virtual environment used for the NCD export:
  python build_nasdaq_series.py --root ~/nasdaq_raw --out ~/nasdaq_continuous
  python build_nasdaq_series.py --self-test

Input: root/minute/{Last,Bid,Ask}/{SYMBOL_MM-YY}/*.parquet
       utc_us (UTC completed-minute timestamp, microseconds), OHLC, volume.
Output per symbol, in out/SYMBOL/:
  SYMBOL_1m.csv      adjusted OHLC and actual Last volume; UTC bar-end times
  execution.parquet raw active-contract OHLC, volume, quote closes, roll markers
  rolls.csv         simultaneous old/new closes, adjustment, raw quote closes
  summary.json      coverage, gap/quote counts, conventions and source paths

The default research rule is not an assertion about the official exchange
roll date: starting 14 calendar days before nominal third-Friday expiry,
switch at the first positive-volume minute close present in BOTH contracts.
The outgoing contract supplies the bar ending at the anchor; the incoming
contract supplies subsequent bars. No future volume comparison, no backward
adjustment, no fabricated candles, no interpolation of quotes, no fees implicit
in adjusted price. This is a research time series, not an execution backtest.

Independent symbol schedules are NOT an execution mapping. To trade MNQ/NNQ on
an NQ signal, use actual same-expiry contracts, timestamps and execution costs
from raw data. Closing bid/ask are not synchronized executable quotes.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

OHLC = ["open", "high", "low", "close"]
RAW_COLS = ["utc_us", *OHLC, "volume"]
MINUTE_US = 60_000_000
NY = ZoneInfo("America/New_York")
QUARTERS = (3, 6, 9, 12)
DEFAULT_SYMBOLS = ("NQ", "MNQ", "NNQ")
MULTIPLIER = {"NQ": 20.0, "MNQ": 2.0, "NNQ": 0.2}


def iso(us):
    if us is None:
        return None
    return pd.Timestamp(int(us), unit="us", tz="UTC").isoformat()


def nominal_friday(year, month):
    first_weekday, _ = calendar.monthrange(year, month)
    return dt.date(year, month, 1 + (4 - first_weekday) % 7 + 14)


def contract_date(name, symbol):
    m = re.fullmatch(re.escape(symbol) + r"_(\d{2})-(\d{2}|\d{4})", name)
    if not m:
        return None
    month, year = int(m[1]), int(m[2])
    if month not in QUARTERS:
        raise ValueError(f"{name}: expected quarterly futures expiry.")
    return year + 2000 if year < 100 else year, month


def discover(root, symbol):
    base = root / "minute" / "Last"
    contracts = []
    for path in base.iterdir():
        if not path.is_dir():
            continue
        key = contract_date(path.name, symbol)
        if key is not None and any(path.glob("*.parquet")):
            contracts.append((key, path.name))
    contracts.sort()
    if not contracts:
        raise ValueError(f"No {symbol} contracts found under {base}")
    for ((y1, m1), n1), ((y2, m2), n2) in zip(contracts, contracts[1:]):
        if 12 * (y2 - y1) + m2 - m1 != 3:
            raise ValueError(f"Missing/duplicate intermediate quarterly contract: {n1} -> {n2}")
    return contracts


def normalize(frame, name, *, last):
    """Align UTC-us index and enforce basic schema; not a new data audit."""
    if frame.empty:
        raise ValueError(f"{name}: empty data.")
    frame = frame.copy()
    t = frame.pop("utc_us")
    if pd.api.types.is_integer_dtype(t.dtype):
        if t.isna().any():
            raise ValueError(f"{name}: missing timestamps.")
        index = t.to_numpy(dtype=np.int64)
    elif pd.api.types.is_datetime64_any_dtype(t.dtype):
        times = pd.DatetimeIndex(pd.to_datetime(t, utc=True))
        if times.hasnans:
            raise ValueError(f"{name}: missing timestamps.")
        # Convert explicitly; pandas may store timestamps in ns, us or ms.
        index = times.as_unit("us").asi8
    else:
        raise ValueError(f"{name}: utc_us must be integer microseconds or datetime.")
    frame.index = pd.Index(index, dtype="int64", name="utc_us")
    frame = frame.sort_index(kind="stable")
    if frame.index.has_duplicates or (frame.index.to_numpy() % MINUTE_US != 0).any():
        raise ValueError(f"{name}: duplicate or off-minute timestamps.")
    if last:
        for col in OHLC:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float64")
        v = pd.to_numeric(frame["volume"], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(v).all() or (v <= 0).any() or (v != np.floor(v)).any():
            raise ValueError(f"{name}: Last volume must be positive integer.")
        frame["volume"] = v.astype(np.int64)
        p = frame[OHLC].to_numpy()
        if (not np.isfinite(p).all() or (p <= 0).any()
                or (frame.low > frame[["open", "close"]].min(axis=1)).any()
                or (frame.high < frame[["open", "close"]].max(axis=1)).any()):
            raise ValueError(f"{name}: invalid Last OHLC.")
    else:
        frame["close"] = pd.to_numeric(frame["close"], errors="raise").astype("float64")
    return frame


def read_contract(root, kind, name):
    """Read one contract at a time; missing quote contracts remain missing."""
    import pyarrow.parquet as pq

    files = sorted((root / "minute" / kind / name).glob("*.parquet"))
    if not files:
        if kind == "Last":
            raise ValueError(f"{name}: no Last parquet files.")
        return pd.DataFrame({"close": pd.Series(dtype="float64")},
                            index=pd.Index([], dtype="int64", name="utc_us"))
    cols = RAW_COLS if kind == "Last" else ["utc_us", "close"]
    # One Arrow dataset per contract; no repeated reads per minute.
    table = pq.read_table([str(p) for p in files], columns=cols)
    return normalize(table.to_pandas(), f"{name}/{kind}", last=kind == "Last")


def get_anchor(old, new, expiry, lead_days, after=None):
    """Earliest *observed* valid overlap in the predeclared roll window."""
    friday = nominal_friday(*expiry)
    # Eligibility begins at NY midnight; this is our fixed research convention.
    start = dt.datetime.combine(friday - dt.timedelta(days=lead_days), dt.time(), NY)
    end = dt.datetime.combine(friday, dt.time(9, 30), NY)
    lo = int(start.timestamp() * 1_000_000)
    hi = int(end.timestamp() * 1_000_000)
    common = np.intersect1d(old.index.to_numpy(), new.index.to_numpy(), assume_unique=True)
    mask = (common >= lo) & (common < hi)
    if after is not None:
        mask &= common > after
    eligible = common[mask]
    if eligible.size == 0:
        details = (f"common range {iso(common[0])} to {iso(common[-1])} "
                   f"({len(common)} minutes)" if common.size else "no shared minutes")
        raise ValueError(f"No shared Last minute in allowed roll window "
                         f"{iso(lo)} to {iso(hi)}; {details}. "
                         "No artificial bridge was created.")
    anchor = int(eligible[0])
    # Never choose a different anchor based on future availability. The
    # incoming contract's later observations are needed to finish this build,
    # but their availability/prices must not determine the selected anchor.
    if not (new.index > anchor).any():
        raise ValueError(f"Incoming contract has no data after roll {iso(anchor)}.")
    old_close = float(old.at[anchor, "close"])
    new_close = float(new.at[anchor, "close"])
    return anchor, old_close, new_close, lo, hi


def quote_pair(bid, ask, index):
    b = bid["close"].reindex(index).to_numpy(dtype=np.float64)
    a = ask["close"].reindex(index).to_numpy(dtype=np.float64)
    valid = np.isfinite(b) & np.isfinite(a) & (b > 0) & (a > 0)
    # Keep raw observations (including crossed/zero), with explicit flags.
    status = np.full(len(index), "missing_or_invalid", dtype=object)
    status[valid & (a > b)] = "positive"
    status[valid & (a == b)] = "zero"
    status[valid & (a < b)] = "crossed"
    spread = np.full(len(index), np.nan, dtype=np.float64)
    good = valid & (a > b)
    spread[good] = a[good] - b[good]
    return b, a, spread, status


def make_segment(last, bid, ask, name, lower, upper, factor, multiplier, roll_to=None):
    """Old bars through anchor, new bars strictly after; no fabricated rows."""
    keep = np.ones(len(last), dtype=bool)
    idx = last.index.to_numpy()
    if lower is not None:
        keep &= idx > lower
    if upper is not None:
        keep &= idx <= upper
    raw = last.loc[keep].copy()
    if raw.empty:
        raise ValueError(f"{name}: active segment empty.")
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"{name}: invalid cumulative adjustment factor.")
    timestamps = pd.to_datetime(raw.index.to_numpy(), unit="us", utc=True)
    adjusted = raw[OHLC].mul(factor)
    adjusted.insert(0, "timestamp", timestamps)
    adjusted["volume"] = raw["volume"]
    adjusted = adjusted.reset_index(drop=True)
    b, a, spread, status = quote_pair(bid, ask, raw.index)
    execution = raw.reset_index()
    execution.insert(1, "timestamp", timestamps)
    execution.insert(2, "contract", name)
    execution["price_multiplier_usd"] = float(multiplier)
    execution["adjustment_factor"] = float(factor)
    execution["bid_close"] = b
    execution["ask_close"] = a
    execution["spread_points_proxy"] = spread
    execution["quote_status"] = status
    execution["roll_at_close"] = False
    if roll_to is not None:
        if int(raw.index[-1]) != upper:
            raise ValueError(f"{name}: segment did not end at roll anchor.")
        execution.loc[execution.index[-1], "roll_at_close"] = True
    # Roll-to contract comes from the ledger; avoid nullable type ambiguity.
    return adjusted, execution


def quote_at(bid, ask, anchor):
    b, a, s, q = quote_pair(bid, ask, pd.Index([anchor], name="utc_us"))
    def finite(x):
        return float(x) if math.isfinite(x) else None
    return dict(bid=finite(b[0]), ask=finite(a[0]), spread=finite(s[0]), status=q[0])


def roll_record(old_name, new_name, expiry, last_old, last_new, bid_old, ask_old,
                bid_new, ask_new, factor, lead_days, after):
    anchor, old_px, new_px, lo, _ = get_anchor(last_old, last_new, expiry, lead_days, after)
    new_factor = factor * old_px / new_px
    adjusted_old = old_px * factor
    adjusted_new = new_px * new_factor
    if not math.isclose(adjusted_old, adjusted_new, rel_tol=1e-12):
        raise ValueError(f"{old_name}: adjustment did not align anchor prices.")
    oldq = quote_at(bid_old, ask_old, anchor)
    newq = quote_at(bid_new, ask_new, anchor)
    row = {
        "roll_timestamp": iso(anchor),
        "roll_utc_us": anchor,
        "eligible_from": iso(lo),
        "nominal_expiry_date": nominal_friday(*expiry).isoformat(),
        "old_contract": old_name,
        "new_contract": new_name,
        "old_close": old_px,
        "new_close": new_px,
        "raw_basis_index_points": new_px - old_px,
        "raw_basis_bps": (new_px / old_px - 1) * 10_000,
        "old_adjustment_factor": factor,
        "new_adjustment_factor": new_factor,
        "adjusted_anchor_close": adjusted_old,
        "old_bid_close": oldq["bid"],
        "old_ask_close": oldq["ask"],
        "old_spread_points_proxy": oldq["spread"],
        "old_quote_status": oldq["status"],
        "new_bid_close": newq["bid"],
        "new_ask_close": newq["ask"],
        "new_spread_points_proxy": newq["spread"],
        "new_quote_status": newq["status"],
    }
    # This is diagnostic information only, not part of the roll decision.
    first_new = int(last_new.index[last_new.index > anchor][0])
    row["first_new_bar_timestamp"] = iso(first_new)
    row["minutes_anchor_to_next_bar"] = (first_new - anchor) // MINUTE_US
    return anchor, new_factor, row


def build_symbol(root, directory, symbol, lead_days):
    import pyarrow as pa
    import pyarrow.parquet as pq

    contracts = discover(root, symbol)
    directory.mkdir()
    csv_path = directory / f"{symbol}_1m.csv"
    roll_path = directory / "rolls.csv"
    writer = None
    rolls = []
    nrows = 0
    quote_counts = {}
    gap_count = 0
    max_gap = 0
    factor = 1.0
    lower = previous_ts = first_ts = None

    def load(name):
        return tuple(read_contract(root, k, name) for k in ("Last", "Bid", "Ask"))

    old = load(contracts[0][1])
    try:
        for i, (expiry, name) in enumerate(contracts):
            upper = None
            new = None
            next_factor = None
            next_name = None
            if i + 1 < len(contracts):
                next_name = contracts[i + 1][1]
                new = load(next_name)
                try:
                    upper, next_factor, record = roll_record(
                        name, next_name, expiry, old[0], new[0], old[1], old[2],
                        new[1], new[2], factor, lead_days, lower)
                except ValueError as exc:
                    raise ValueError(f"{name} -> {next_name}: {exc}") from exc
                rolls.append(record)

            research, execution = make_segment(*old, name, lower, upper, factor,
                                              MULTIPLIER[symbol], roll_to=next_name)
            ts = execution["utc_us"].to_numpy()
            if previous_ts is not None and ts[0] <= previous_ts:
                raise ValueError(f"{name}: overlapping/backward stitched segments.")
            if first_ts is None:
                first_ts = int(ts[0])
            deltas = np.diff(ts, prepend=previous_ts if previous_ts is not None else ts[0])
            gap_count += int((deltas > MINUTE_US).sum())
            max_gap = max(max_gap, int(deltas.max() // MINUTE_US))
            previous_ts = int(ts[-1])
            for status, num in execution["quote_status"].value_counts().items():
                quote_counts[str(status)] = quote_counts.get(str(status), 0) + int(num)

            # ISO timestamps and true trade volume; no fake dollar/tick volume.
            research.to_csv(csv_path, mode="a", header=nrows == 0, index=False,
                            date_format="%Y-%m-%dT%H:%M:%SZ")
            table = pa.Table.from_pandas(execution, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(directory / "execution.parquet", table.schema,
                                          compression="zstd")
            writer.write_table(table)
            nrows += len(research)
            print(f"  {symbol} {name}: {len(research):,} bars"
                  + (f" | roll {iso(upper)} -> {next_name}" if upper is not None else ""),
                  flush=True)
            del research, execution, table
            if new is not None:
                old = new
                lower = upper
                factor = next_factor
    finally:
        if writer is not None:
            writer.close()

    pd.DataFrame(rolls, columns=list(rolls[0]) if rolls else [
        "roll_timestamp", "old_contract", "new_contract"]).to_csv(roll_path, index=False)
    summary = {
        "symbol": symbol,
        "source": str(root),
        "source_contract_count": len(contracts),
        "first_contract": contracts[0][1],
        "last_contract": contracts[-1][1],
        "roll_count": len(rolls),
        "rows": nrows,
        "start": iso(first_ts),
        "end": iso(previous_ts),
        "roll_rule": "First common positive-volume Last bar ending in eligible window; "
                     "old through anchor, new after; no volume ranking.",
        "eligibility_lead_calendar_days": lead_days,
        "eligibility_start_timezone": "America/New_York",
        "nominal_expiry_rule": "Third Friday; not an exchange holiday calendar.",
        "adjustment": "Causal forward ratio on simultaneous Last closes",
        "initial_factor": 1.0,
        "final_factor": factor,
        "gaps_over_one_minute": gap_count,
        "largest_gap_minutes": max_gap,
        "largest_roll_gap_minutes": max((row["minutes_anchor_to_next_bar"] for row in rolls), default=0),
        "active_quote_counts": quote_counts,
        "active_positive_quote_fraction": quote_counts.get("positive", 0) / nrows,
        "rolls_with_positive_quotes_both_contracts": sum(
            r["old_quote_status"] == r["new_quote_status"] == "positive" for r in rolls),
        "limits": [
            "No holiday/session gap classification or minute synthesis.",
            "Raw decoder/native reference not independently verified.",
            "Roll closes are minute-bar proxies, not synchronized fills.",
            "No exact traded notional or trade counts in Last input.",
            "No trading costs applied; each symbol uses independent roll anchors.",
            "No later contract fabricated after last available expiry."
        ],
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{symbol}: {nrows:,} bars | {len(rolls)} rolls | "
          f"{summary['start']} -> {summary['end']} | "
          f"largest roll gap {summary['largest_roll_gap_minutes']} min | "
          f"positive quote coverage {summary['active_positive_quote_fraction']:.2%}", flush=True)
    return summary


def build(root, out, symbols, lead_days):
    # Build into a temporary sibling and publish only after every requested
    # symbol succeeds. Never overwrite prior output or modify raw data.
    root, out = root.expanduser().resolve(), out.expanduser().resolve()
    if not (root / "minute" / "Last").is_dir():
        raise ValueError(f"Raw Last directory does not exist: {root / 'minute' / 'Last'}")
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Choose a new --out directory.")
    if out.is_relative_to(root):
        raise ValueError("Output must be outside the raw data directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".building-", dir=out.parent))
    try:
        summaries = [build_symbol(root, tmp / s, s, lead_days) for s in symbols]
        (tmp / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
        if out.exists():
            raise ValueError(f"Output appeared during build: {out}")
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"Finished: {out}", flush=True)


def self_test():
    # Synthetic 3-contract chain: an artificial +50% basis at the first roll
    # and -25% at the second, with actual within-contract returns preserved.
    def bars(times, prices):
        p = np.asarray(prices, dtype=float)
        t = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).as_unit("us").asi8
        return normalize(pd.DataFrame(dict(utc_us=t, open=p, high=p*1.001,
                                           low=p*.999, close=p, volume=10)),
                         "synthetic", last=True)

    def quotes(frame, offset):
        q = frame[["close"]].copy()
        q["close"] += offset
        return q

    a = bars(["2024-03-07 14:29", "2024-03-07 14:30", "2024-03-07 14:31"],
             [98, 100, 103])
    b = bars(["2024-03-07 14:30", "2024-03-07 14:31", "2024-03-07 14:32",
              "2024-06-13 14:30", "2024-06-13 14:31"],
             [150, 153, 156, 200, 201])
    c = bars(["2024-06-13 14:30", "2024-06-13 14:31"], [150, 153])
    N = lambda x: quotes(x, -.25)
    P = lambda x: quotes(x, .25)
    t1, f1, r1 = roll_record("NQ_03-24", "NQ_06-24", (2024, 3), a, b,
                            N(a), P(a), N(b), P(b), 1.0, 14, None)
    t2, f2, r2 = roll_record("NQ_06-24", "NQ_09-24", (2024, 6), b, c,
                            N(b), P(b), N(c), P(c), f1, 14, t1)
    aa, ae = make_segment(a, N(a), P(a), "NQ_03-24", None, t1, 1, 20, "NQ_06-24")
    bb, be = make_segment(b, N(b), P(b), "NQ_06-24", t1, t2, f1, 20, "NQ_09-24")
    cc, ce = make_segment(c, N(c), P(c), "NQ_09-24", t2, None, f2, 20)
    combined = pd.concat([aa, bb, cc], ignore_index=True)
    raw = pd.concat([ae, be, ce], ignore_index=True)
    assert combined.timestamp.is_monotonic_increasing and not combined.timestamp.duplicated().any()
    assert len(combined) == 6 and list(combined.volume) == [10]*6
    np.testing.assert_allclose(combined.close, [98, 100, 102, 104, 200*2/3, 200*2/3*153/150])
    np.testing.assert_allclose(raw.close, [98, 100, 153, 156, 200, 153])
    np.testing.assert_allclose(combined.close.to_numpy()[2] / combined.close.to_numpy()[1],
                               153 / 150)
    assert raw.roll_at_close.sum() == 2
    assert (raw.quote_status == "positive").all()
    assert r1["raw_basis_index_points"] == 50 and r2["raw_basis_index_points"] == -50
    assert r1["minutes_anchor_to_next_bar"] == 1
    # Appending later data or changing later prices does not change first roll.
    # A prefix containing the first incoming bar can already decide the anchor.
    b_prefix = b.iloc[:2]
    assert get_anchor(a, b_prefix, (2024, 3), 14)[:3] == get_anchor(a, b, (2024, 3), 14)[:3]
    b_changed = b.copy()
    b_changed.loc[b_changed.index > t1, "close"] *= 2
    assert get_anchor(a, b_changed, (2024, 3), 14)[:3] == get_anchor(a, b, (2024, 3), 14)[:3]
    # No earlier/out-of-window overlap, crossed quote or missing quote is fabricated.
    try:
        get_anchor(a, c, (2024, 3), 14)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonoverlapping contracts must fail.")
    q = N(a).iloc[:1]
    _, _, sp, status = quote_pair(q, quotes(a, -.5), a.index)
    assert list(status) == ["crossed", "missing_or_invalid", "missing_or_invalid"]
    assert np.isnan(sp).all()
    assert nominal_friday(2024, 3) == dt.date(2024, 3, 15)
    assert contract_date("NQ_03-10", "NQ") == (2010, 3)
    print("Synthetic tests passed: causal roll decision, two compounded adjustment "
          "factors, raw price retention, unique UTC bars, exact volume, missing/crossed "
          "quote flags, missing-overlap rejection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("~/nasdaq_raw"))
    parser.add_argument("--out", type=Path, default=Path("~/nasdaq_continuous"))
    parser.add_argument("--symbols", nargs="+", choices=DEFAULT_SYMBOLS,
                        default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--roll-lead-days", type=int, default=14,
                        help="Fixed number of calendar days before nominal expiry "
                             "on which roll eligibility begins (default 14).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 1 <= args.roll_lead_days <= 28:
        parser.error("--roll-lead-days must be in [1,28].")
    if len(set(args.symbols)) != len(args.symbols):
        parser.error("Duplicate symbols.")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        parser.error("pyarrow is required. Install numpy pandas pyarrow tzdata in your active venv.")
    try:
        build(args.root, args.out, args.symbols, args.roll_lead_days)
    except (ValueError, OSError) as exc:
        print(f"CONSTRUCTION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
