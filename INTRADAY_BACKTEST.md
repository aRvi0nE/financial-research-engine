# Intraday trend — exploratory development backtests

This update adds five new Python files. It does not replace the previously
installed predictive-power study, Donchian engine, or weight validation.
Requires the prior intraday_trend_study.zip and weight_validation_update.zip
plus the existing research engine.

    cd ~/projects/financial_research_engine
    source .venv/bin/activate
    python run_intraday_backtest.py

The default source is the original saved training split
results/20261218T013640_689659Z. If needed, use --data with the original split
directory. Alternatively use the original minute CSV and the original
exclusive cutoff (copy it from the original split summary):

    python run_intraday_backtest.py --data BTCUSDT_1m.csv --cutoff '2025-02-01T15:12:12+00:00'

No test dataset is opened. Raw CSV mode reads the file then discards every
row at or after the cutoff before indicators, fitting or simulations.
The default is long-short; --long-only suppresses bearish entries. That
is a separate exploratory variant, not chosen by the test.

## Why run this after the significance failure?

The full-development discovery screen returned no significant configurations
(p=0.1002). This result is unchanged. The backtest includes:

1. The original, predefined 5-minute strategy (EMA 16, breakout 8, ER 20,
   threshold 0.4, noise band 14 sessions), with no learned parameters.
2. The normal research pipeline in each chronological fold.

The second path only trades configurations that actually meet the statistical
criteria inside that fold's training period. If none qualify, it stays in cash.
No non-significant candidate is silently promoted. Fold results are
exploratory because we have already seen the development-screen outcomes.

## Chronological selection

Reuse the existing protocol's initial four-year history, followed by complete
six-month evaluation folds, expanding the fitting period at each boundary.
On the original data this is six folds. Each fold computes the same
directional tests on all 375 configurations and all four forward horizons
(1,500 comparisons). Outcome endpoints must occur before the fitting cutoff.
All feature calculations use past information; cached causal indicator
values can be reused. Same 84-calendar-day joint block bootstrap, 4,999
draws, 5% family correction, three-adjacent-values per parameter dimension
plateau rule and correlation filter. Equal-weight signals are selected without
looking at future fold returns. The full-development failure does not imply
every shorter historical fitting period must fail.

## Execution

Both exit rules described in the supplied video are backtested separately:

* Fixed initial stop at twice ATR; otherwise close by 15:55 NY.
* The same initial stop plus a ratcheting stop 3.5 ATR away from the best
  favorable price; otherwise close by 15:55 NY.

Use a 14-candle arithmetic true-range ATR, exponentially smoothed with
alpha=1/14, initialized at the first valid true range (not a separate
optimization axis). The exact ATR initialization/length is an explicit
reconstruction assumption; the transcript alone does not fully specify it.
ATR is calculated on the signal's candle size. Entry and exit processing:

1. A completed signal candle can place an order at the next minute open
   (that minute's opening timestamp equals the signal completion time).
   Stop distance is based on the ATR already known when the signal completes.
2. One position at a time per signal sleeve. No scaling in, no reversal
   on an opposite signal while in a position; stops and session end are
   the exit rules. If stopped, a later qualifying candle can enter again.
3. Examine the actual subsequent 1-minute high/low against the active stop.
   A gap through the stop fills at the adverse opening price, not the stop.
   Stop hits precede updates from that minute. The minute OHLC does not
   determine the exact intra-minute price path, so trailing changes take
   effect only after a completed strategy candle. The favorable extreme
   tracks the observed minute highs/lows since entry.
4. Force close at the last 15:55 completed minute close. There is no
   overnight position.
5. The same historical cost assumptions used in prior research are applied:
   0.105% each side; 6% annual short borrow, approximated at minute
   resolution; 10% short maintenance margin. No extra leverage. These
   assumptions are not verified executable venue quotes. Shorts are
   synthetic spot-margin positions, not a perpetual funding backtest.
   Each entry uses up to 100% of its sleeve's available capital.
6. Mark an incomplete required 09:41–15:55 minute session unavailable
   for all variants; record it in incomplete_sessions.csv, leave the
   sleeves in cash. This is a retrospective data-quality exclusion,
   not a tradable rule; inspect how many days are excluded. The benchmark
   holds throughout the same calendar days. Within-day stop fills remain
   idealized; additional actual slippage/order-book constraints are absent.

This uses separate, equal-capital sleeves instead of pretending that
different strategy-candle stop fills can all be executed as the same
combined close-price forecast. Rebalance allocations once per UTC day
when positions are flat. Each sleeve pays its own round-trip costs; orders
are not netted across sleeves. As before, the equity paths compound calendar
daily returns including weekends and zero-trading days. This allocation
model differs deliberately from the old simultaneous forecast-netting model;
weight comparisons are for this explicit execution model only.

## Weight validation

For each of the two exit variants independently:

* If a fold has at least two selected sleeves, simulate their fitting-history
  trades and calculate daily net returns, without using evaluation results.
* Reuse the same bounded long-only allocation simplex grid from the previous
  weighting module, 234-day rolling training windows, average tied best
  Sharpe weights per window and average all window winners. Allocation
  weights are nonnegative even though underlying sleeves can hold shorts.
* Reuse the exact existing CSCV PBO diagnostic for fixed candidate allocation
  paths: 16 chronological blocks and all 8/8 splits. No separate arbitrary
  PBO threshold. A sleeve-level margin exit is not a liquidation of the
  whole portfolio. Whole-portfolio ruin is recorded as terminal in the PBO
  candidate paths.
* Apply the existing paired studentized Sharpe-gap bootstrap to completed
  earlier development evaluation folds. Only adopt fitted weights in a
  subsequent evaluation fold if the earlier fitted weights improved Sharpe
  significantly (positive difference, p<0.05, positive lower confidence
  bound). Otherwise use equal allocation. The final development comparison
  describes the data; it does not revise an earlier allocation decision.
* With zero or one selected sleeve there is no meaningful weight search.
  If every fold has no qualified sleeve, the selected, equal, and trained
  portfolio paths all stay in cash.

This is conditional evaluation of weights of executed sleeves, not the old
close-only weight C++ simulator. Same statistical decision rules, different
execution input appropriate for separate stops and fills. No decision between
the fixed and trailing exits is made automatically.

Results are in results/intraday_backtest_<timestamp>:
summary.json, daily_equity.csv, daily_strategy_returns.csv,
fixed_stop_equity.png, trailing_stop_equity.png, incomplete_sessions.csv,
sleeve_trades.csv (raw per-sleeve logs over fitting and evaluation history),
and per-fold selection and weight diagnostics. If no trained weights are
testable, that is reported explicitly.

The full study was not executed in preparing this update; syntax was checked.
