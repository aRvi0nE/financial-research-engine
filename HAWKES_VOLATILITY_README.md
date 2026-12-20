# Hawkes-inspired volatility prediction

This is a development study, not a trading strategy or a Donchian filter.
All files in this archive are additive. No existing methodology, trading
engine, strategy, parameter selection, or cached result is overwritten.

## Run

Extract the ZIP into the existing financial_research_engine project root.
In WSL:

    cd ~/projects/financial_research_engine
    source .venv/bin/activate
    python run_hawkes_study.py

The default data folder is results/20261218T013640_689659Z, the original
saved split. Only its train.csv and summary.json are opened. If that path
differs, use --data with your saved split folder. If train.csv does not
contain high/low/close, use the original minute data with the exact original
training.exclusive_cutoff value from summary.json:

    python run_hawkes_study.py --data BTCUSDT_1m.csv --cutoff 'YOUR_ORIGINAL_EXCLUSIVE_CUTOFF'

The raw file variant reads the CSV but retains only earlier rows for calculations.
Timestamp means candle completion, as in the existing loader. For BTC
open_time_us the loader adds one minute; other numeric timestamp columns
require --timestamp-unit. This implementation assumes a 24/7 minute grid.

## 1. Predictors

Fixed UTC time candles: 1min, 5min, 15min, 1h, 4h, 12h, 1d.
ATR durations: 7, 14, 28, 56 calendar days.
Half-lives: 15min, 1h, 4h, 12h, 1d, 3d, 7d.
Exclude half-lives shorter than the candle size. Total: 156 Hawkes variants
and 28 unsmoothed normalized-range variants.

For a completed candle, calculate:

    TR = max(log(high/low), abs(log(high/previous_close)),
                           abs(log(low/previous_close)))
    ATR = arithmetic mean of TR over the previous ATR-duration window
    R = log(high/low) / ATR

ATR excludes the current candle so that a shock is compared with the
volatility known immediately before it. Missing source minutes invalidate
their containing bar; the ATR requires at least 95% valid observations in a
full calendar window. A gap does not become a one-candle true range.

The Hawkes-inspired indicator H is an exponentially weighted average of R.
The weight given to an observation of age a is 2**(-a/half_life).
Divide the weighted sum by the sum of weights, including only valid R
observations. Missing bar slots still consume time. Publish H only when the
current R is valid and at least five half-lives have elapsed since the first
valid R. This normalized exponential filter is proportional to the video's
accumulation for regularly spaced complete data after warm-up; it is not
a fitted point-process Hawkes model or an estimated event intensity.

## 2. Observations and targets

Reuse the existing CUSUM event generator on original observed minute closes:
100 daily observations for volatility, threshold 1. No sampling-method
ranking or calibration partition is needed because this study uses fixed time
candles. At each event, use the last completed candle of each configuration.
If that scheduled bar is missing, do not forward-fill it.

The target is future RMS five-minute log returns divided by preceding
14-calendar-day RMS five-minute log returns. The four forward windows are
1h, 4h, 1d, 7d. Both past and future returns use five-minute intervals
anchored to the event itself. For instance, an event at 10:03 uses a last
past return from 09:58 to 10:03, and first future return from 10:03 to 10:08.
All relevant endpoints must be present. No future target may cross the
training boundary. All hypotheses use the exact same complete event rows,
including every target and predictor. This can reduce the sample.

## 3. Statistical test

The general association module accepts two timestamp-aligned DataFrames,
predictors X and targets Y, without needing prices. It uses the centered
OLS influence and joint calendar-block bootstrap approach from our existing
directional predictive-power study, generalized to continuous predictors.
It leaves the existing directional test unchanged.

For each horizon, standardize each predictor to mean zero and variance one.
Estimate a linear slope of the target on H and, separately, on raw R.
Also estimate the slope of H with R included as a control variable.
A positive slope means higher predicted future relative volatility; the
conditional slope measures additional linear information beyond the
contemporaneous normalized range. This is not a test of price direction.

For each slope, obtain its centered OLS influence (residual multiplied by the
centered predictor, divided by its variance; for the conditional slope,
first remove the linear effect of R from both H and Y). Sum influences by
UTC day. Resample the same consecutive calendar-day blocks for all
hypotheses, wrapping at the ends of the sample. The final block is truncated
to preserve the original number of days. Empty calendar days remain in the
sample. Use 112 days per block, fixed as twice the longest configured ATR
window; this is a conservative heuristic, not a guarantee of adequate
dependence modeling. Use 4,999 draws with seed 42. The SD of each resampled
mean influence estimates that slope's standard error. Compare the observed
slope divided by its standard error with the largest corresponding centered
resampled statistic across the entire family on every draw.

There are 624 marginal Hawkes tests, 112 marginal range tests and 624
conditional Hawkes tests = 1,360 planned comparisons. All testable comparisons
share one maximum-statistic correction. Adjusted p below 0.05 and positive
slope are required. Undefined slopes are marked NOT_TESTABLE, not accepted.
The study flags added information only when both the marginal Hawkes and
conditional Hawkes tests pass for the same configuration and horizon.
This tests training-period predictive association, not causal relationships
or future trading performance. Because both the indicator and target are
volatility-normalized, some association may come from volatility persistence
or normalization. Results do not establish deployable trading edge.

## 4. Outputs

A new results/hawkes_volatility_* folder:
- predictive_power.csv: one row per Hawkes variant and return window,
  including raw range and additional-information comparison.
- all_tests.csv: all hypotheses with slopes, bootstrap standard errors,
  statistics, adjusted p-values and testability.
- summary.json: data boundaries, sample counts, fixed settings, verdict.
- predictors.csv, targets.csv, events.csv: exact common sample for audit.

Send predictive_power.csv and summary.json after running. No weights, trade
simulation, or holdout performance tests are performed.

## 5. Plateau analysis (included automatically)

For an already completed run, do not repeat the bootstrap:

    python run_hawkes_study.py --plateau-only

This chooses the newest completed Hawkes folder under results. Alternatively
pass its exact directory after --plateau-only.

For each candle size and future window separately, a cell passes when both
the marginal Hawkes slope and conditional Hawkes slope are positive and
their already-corrected p-values are below 0.05. Use the existing
three-consecutive-parameter rule on both axes: a plateau is a fully passing
rectangle of at least three consecutive ATR values and three consecutive
half-lives. Return all maximal rectangles, not just the one with the highest
score. Overlapping rectangles are possible. Select a representative from
each rectangle by taking the arithmetic midpoint in days and hours on each
axis and choosing the closest already-tested value (ties prefer larger).
No finer grid is tested, no new p-values are computed, and no correlation
pruning or parameter selection by test-period performance is performed.

Outputs: plateaus.csv with boundaries and tested midpoint representatives;
plateau_1h.png, plateau_4h.png, plateau_1d.png, plateau_7d.png with one
heatmap per candle size. Colours/numbers show the incremental regression
slope; green outlines show cells passing both tests; dashed black outlines
mark plateaus, with a star on the midpoint. Grey cells have no available
effect. Axis spacing represents consecutive grid settings, not equal
elapsed time. These are exploratory development-grid plateaus, not new
independent significance tests or proof of trading performance.
