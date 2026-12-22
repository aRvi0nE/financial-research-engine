"""Read-only, development-only price/funding coverage audit of cached panels.

This is a diagnostic, not a trading rule. Last observations in the complete
historical prefix must never be treated as known future delisting dates.
No raw data, source code, checkpoints or research results are modified.
"""
import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import runpy
import numpy as np
import pandas as pd


def timestamp_at(clock, mask, last=False):
    positions = np.flatnonzero(mask)
    return str(clock[positions[-1 if last else 0]]) if positions.size else ''


def counts(clock, close, volume, eligible, fresh, funding_times):
    n = len(clock)
    if any(np.shape(x) != (n,) for x in (close, volume, eligible, fresh)):
        raise ValueError('Mismatched audit columns')
    price = np.isfinite(close) & (close > 0)
    observed = price & np.isfinite(volume) & (volume >= 0)
    traded = observed & (volume > 0)
    zero = observed & (volume == 0)
    live = eligible & traded
    live_missing = live & ~fresh
    zero_missing = eligible & zero & ~fresh
    slots = np.flatnonzero(traded)
    after = np.zeros(n, bool)
    if len(slots):
        after[slots[-1] + 1:] = True
    else:
        after[:] = True
    first_funding = str(funding_times[0]) if len(funding_times) else ''
    last_funding = str(funding_times[-1]) if len(funding_times) else ''
    # These are descriptive categories, NOT a causal decision rule.
    if len(funding_times):
        before = clock < funding_times[0]
        tail = clock > funding_times[-1]
        middle = ~(before | tail)
    else:
        before = np.ones(n, bool)
        tail = middle = np.zeros(n, bool)
    # Report actual price changes inside zero-volume runs. A flat continuation
    # after the final observed trade is materially different from real trading.
    changes = np.zeros(n, bool)
    changes[1:] = price[1:] & price[:-1] & (close[1:] != close[:-1])
    def ct(x): return int(np.count_nonzero(x))
    return dict(
        eligible_bars=ct(eligible), eligible_traded_bars=ct(live),
        eligible_zero_volume_bars=ct(eligible & zero),
        eligible_no_valid_price_volume_bars=ct(eligible & ~observed),
        first_trade=timestamp_at(clock, traded),
        last_trade=timestamp_at(clock, traded, last=True),
        last_priced_bar=timestamp_at(clock, observed, last=True),
        eligible_zero_after_last_trade=ct(eligible & zero & after),
        eligible_zero_after_last_trade_price_changes=ct(eligible & zero & after & changes),
        first_eligible_zero_after_last_trade=timestamp_at(clock, eligible & zero & after),
        last_eligible_zero_after_last_trade=timestamp_at(clock, eligible & zero & after, last=True),
        first_funding=first_funding, last_funding=last_funding,
        funding_event_count=len(funding_times),
        eligible_zero_without_funding=ct(zero_missing),
        eligible_terminal_zero_without_funding=ct(zero_missing & after),
        eligible_traded_without_funding=ct(live_missing),
        traded_uncovered_before_first_funding=ct(live_missing & before),
        traded_uncovered_between_funding=ct(live_missing & middle),
        traded_uncovered_after_last_funding=ct(live_missing & tail),
        first_traded_without_funding=timestamp_at(clock, live_missing),
        last_traded_without_funding=timestamp_at(clock, live_missing, last=True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/btc_residual.py')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from recover_selection_checkpoints import cache_path
    from research.general.perpetual_sleeves import read_funding, funding_arrays
    from research.general.pipeline import ExecutionBlocked
    config = runpy.run_path(args.config)['CONFIGS']['bullish']
    study = config['strategy'].study
    loader = config['strategy'].loader
    settings = config['execution'].ledger.settings
    boundary = pd.Timestamp(config['cutoff'])
    path = cache_path(loader, config['data'], boundary)
    print('Reading cached development panel:', path, flush=True)
    reader = pq.ParquetFile(path)
    schema = reader.schema_arrow
    index_name = schema.pandas_metadata['index_columns'][0]
    def column(name):
        return reader.read(columns=[name], use_threads=False).column(0)
    clock = pd.DatetimeIndex(column(index_name).to_pandas()).as_unit('ns')
    expected = pd.date_range(loader.start + study.base_step, boundary,
                             freq=study.base_step, inclusive='left', name='timestamp')
    if not clock.equals(expected.as_unit('ns')):
        raise ValueError('Cache does not match the declared development prefix')
    fields = {ast.literal_eval(name): name for name in schema.names if name != index_name}
    symbols = sorted(s for field, s in fields if field == 'close')
    print(f'{len(clock):,} native bars; {len(symbols)} historical instruments; cutoff {boundary}', flush=True)
    print('Reading actual funding events within the development prefix...', flush=True)
    funding = read_funding(settings.funding_root, clock[0] - pd.Timedelta(days=2), clock[-1],
                           settings.funding_timestamp_unit)
    groups = {str(s): v for s, v in funding.groupby('symbol', sort=False, observed=True)}
    empty = funding.iloc[:0]
    records = []
    for number, symbol in enumerate(symbols, 1):
        close = column(fields['close', symbol]).to_numpy(zero_copy_only=False)
        volume = column(fields['quote_volume', symbol]).to_numpy(zero_copy_only=False)
        if symbol == study.benchmark:
            eligible = np.ones(len(clock), bool)
        else:
            v = column(fields['universe_eligible', symbol])
            if v.null_count:
                raise ValueError(f'Null eligibility for {symbol}')
            eligible = v.to_numpy(zero_copy_only=False).astype(bool, copy=False)
        group = groups.get(symbol, empty)
        times = pd.DatetimeIndex(group.funding_time).sort_values()
        problem = ''
        try:
            rate, seen, fresh = funding_arrays(group, clock, [symbol], frequency=study.base_frequency)
            result = counts(clock, close, volume, eligible, fresh[:, 0], times)
            del rate, seen, fresh
        except ExecutionBlocked as exc:
            problem = str(exc)
            # Keep price diagnostics; coverage counts are unknown, not zero.
            result = counts(clock, close, volume, eligible, np.zeros(len(clock), bool), times)
            for k in result:
                if 'without_funding' in k or 'uncovered' in k:
                    result[k] = None
        records.append(dict(symbol=symbol, funding_schedule_error=problem, **result))
        print(f'{number}/{len(symbols)} {symbol}: '
              f'eligible zero-volume bars after final trade={result["eligible_zero_after_last_trade"]:,}; '
              f'positive-volume bars without funding={result["eligible_traded_without_funding"]}', flush=True)
        del close, volume, eligible
    report = pd.DataFrame(records)
    out = args.output or Path('results') / ('contract_coverage_audit_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.csv')
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print('\n=== AUDIT SUMMARY ===')
    print('Instruments:', len(report))
    print('Terminal zero-volume prices while eligible:', int(report.eligible_zero_after_last_trade.sum()),
          'bars across', int(report.eligible_zero_after_last_trade.gt(0).sum()), 'instruments')
    print('Positive-volume bars without validated funding:', int(report.eligible_traded_without_funding.sum()),
          'bars across', int(report.eligible_traded_without_funding.gt(0).sum()), 'instruments (excludes schedule errors)')
    print('Funding schedule errors:', int(report.funding_schedule_error.ne('').sum()))
    bad = report[(report.eligible_zero_after_last_trade > 0) | (report.eligible_traded_without_funding > 0) |
                 report.funding_schedule_error.ne('')]
    columns = ['symbol', 'last_trade', 'last_funding', 'eligible_zero_after_last_trade',
               'eligible_terminal_zero_without_funding', 'traded_uncovered_before_first_funding',
               'traded_uncovered_between_funding', 'traded_uncovered_after_last_funding', 'funding_schedule_error']
    if len(bad):
        print(bad[columns].to_string(index=False))
    else:
        print('No issues in these specific categories.')
    print('Full audit:', out.resolve())
    print('Diagnostic only; no contracts were removed and no checkpoints were changed.')


if __name__ == '__main__':
    main()
