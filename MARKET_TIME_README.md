# Market-time update — NQ Donchian, development only

Install over the existing project **after** nasdaq_donchian_study.zip.
The original strategy definitions, forecast alignment, CUSUM, selection and
other engine modules remain prerequisites. No dataset is bundled.

```bash
cd ~/projects/financial_research_engine
source .venv/bin/activate
# unzip -o /path/to/market_days_update.zip
python -m unittest discover -s tests -p test_market_days.py -v
python run_nasdaq_market_days.py
```

Defaults to ~/nasdaq_continuous/NQ/NQ_1m.csv and existing immutable exclusive
holdout cutoff **2023-07-28T06:50:24Z**. The older calendar-day study can still
be reproduced with run_nasdaq_donchian.py; no changes to historical results.

## Definition of market time

Per the requested direct time-series sequence, increment the clock one step
for each actual observed source minute Last row. One market-day **equivalent**
is a configurable fixed number of native observations. For NQ we use 1,380
(23 hours x 60 minutes), the nominal regular CME Globex session duration:
https://www.cmegroup.com/markets/equities/nasdaq/e-mini-nasdaq-100/specs
The legacy published 2013 schedule also totals 23 hours after its scheduled
intraday halt:
https://www.cmegroup.com/trading/equity-index/files/emini-nasdaq-100-futures-options.pdf

This is **not** a count of the actual historical exchange sessions. Early
closes and missing source observations can make 1,380 observed rows span
more or less than a real session. We deliberately do not invent bars or add
clock steps for absent source observations. This addresses the user's
sequence-index requirement; it does not prove trade-feed completeness.
For other markets set observations_per_day explicitly. Do not select this
conversion using results.

The target at horizon h is P[i+h*1380]/P[i]-1. Internally a synthetic,
right-closed, uniform observation clock represents each 1,380 rows as a
day. Integer arithmetic guarantees that adding h synthetic days lands
exactly h*1380 source rows later. Real UTC timestamps stay separate;
cutoff enforcement and report dates use them. No synthetic price, quote, or
volume is created. All four forward horizons remain on the same common
events, with available targets differing only at the end of the dataset.

## Converted durations

- Prediction: 1/7/30/90 market-day equivalents = 1,380/9,660/41,400/124,200
  subsequent observed rows.
- The 76 original Donchian coordinates remain 0.5 through 365 days, now
  measured in market-day equivalents. Preserve the original strict
  prior-close breakout formula and persistent state. For example 0.5
  market-day is 690 observed rows, and 365 market-days is 503,700 rows.
  The original labels ending in 'h' refer to 1/24 of a market-day equivalent,
  NOT an elapsed real-world hour.
- Native count bars: 1, 5, 15, 60, and 240 sequential observed minute rows;
  each volume representation retains its original adaptive activity
  construction. No real-world clock bin or quote coverage rule is needed
  for a sequence count bar. Thus the representation names 1min/5min/etc
  are nominal source-row count labels, not guaranteed elapsed durations.
- Keep the original three-nominal-period constraint measured in source
  rows: the first 0.5-market-day lookback is shorter than 3 * 240 rows.
  Therefore 4h/12h is ineligible; 1,516 comparisons planned, not 1,520.
- Initial 20% calibration in completed market-day chunks, 30 completed
  chunks for adaptive activity thresholds. Sampling diagnostics use
  non-overlapping 5- and 21-market-day blocks (nominal week/month), the
  original four metric formulas, and original Pareto ranking.
- CUSUM uses raw observed closes, daily volatility EWM span 100 completed
  market-day equivalents, threshold 1. No boundary resets.
- The original one-sided binary conditional-return max-statistic block
  bootstrap uses the same fixed 4,999 draws, seed 42, block length 180
  market-day equivalents, positive effect and globally adjusted p<0.05.
  Right-closed daily aggregation matches the observation chunks.
- Same 3-consecutive-point plateau rule and complete-link absolute 0.8
  correlation threshold. No new grid, sign inversion, or Sharpe tuning.

## Scope / code

research/market_clock.py and research/market_sampling.py are strategy
agnostic; the market-day count, native candle counts, and week/month
lengths are explicit inputs. The generic fixed-grid screen accepts a
sampling provider and real timestamp mapping. It reuses the established
CUSUM, forecast, maxT, plateau and correlation implementations.
The optional arguments on the shared diagnostics and binary bootstrap
preserve default calendar-clock behavior. This is a separate market-time
development-stage runner, not a change to the earlier intraday strategy
whose rules use actual exchange sessions. Walk-forward/execution and
weight-fitting clocks must be connected to the same sequence clock if we
get that far: they are *not* run or changed by this patch.

## Results and checks

Directory results/donchian_nq_market_days_TIMESTAMP contains the earlier
study outputs with market-time plot labels, plus event_coverage.csv with
actual UTC event time, row number, internal coordinate and each exact
target eligibility flag. event_coverage_by_year.csv uses actual UTC years.
The summary exposes real calibration/evaluation timestamp boundaries as
well as the internal sequence-clock values, which are not real dates.
All days in horizon/bootstrap/strategy-related parameters are market-day
equivalents; synthetic years/dates are internal only.

Five new tests check exact native row offsets for all NQ horizons, calendar
gap invariance, the three-candle constraint, count-based sampling, and
end-to-end bootstrap/real timestamp audit. Previous five synthetic tests
also pass. Actual user NQ data are local to the user's computer; no actual
market study run here.
