# Intraday trend strategy — development predictive-power screen

## Run

Extract the ZIP into the existing financial_research_engine project root.
Requires the existing research/data.py and research/general/forecast_validation.py
(from the Hawkes validation update). No existing files are replaced.

    cd ~/projects/financial_research_engine
    source .venv/bin/activate
    python run_intraday_trend.py

Default source: results/20261218T013640_689659Z. The saved split's train.csv
and summary.json are opened. The training dates and row count must match
the original split. The saved test.csv is never opened.

If necessary, specify the original split folder using --data. If its train.csv
does not contain genuine open, high, low and close columns, use:

    python run_intraday_trend.py --data BTCUSDT_1m.csv --cutoff 'YOUR_ORIGINAL_EXCLUSIVE_CUTOFF'

Copy the exact training.exclusive_cutoff value from the original split
summary.json. This raw-file alternative reads the CSV and discards all
observations at or after the cutoff before calculating any indicators or
outcomes. Never create a new split for comparison. Numeric timestamp
columns require --timestamp-unit; open_time_us is interpreted by the existing
loader as the candle's start and moved forward one minute.

## 1. Strategy inputs

This first study evaluates entry conditions only. It does not simulate
positions, stops, fees, shorting, leverage or the published exit rules.

For an eligible candle ending at t, the bullish conditions are:

* Close > EMA of closes, and EMA > the EMA on the previous candle.
* Close > the maximum high of the preceding breakout-lookback candles,
  excluding the current candle.
* Kaufman efficiency ratio (ER) > threshold.
* Close > upper session noise band.

Bearish conditions reverse the price, EMA slope, breakout and noise-band
inequalities. ER is unchanged. ER is absolute net close-price movement over
L candles divided by the sum of absolute close-price changes over those
L candles; when that denominator is zero with sufficient history, ER is zero.

Each completed candle that satisfies all four conditions gives +1 or -1.
Every remaining eligible candle gives zero. These are entry opportunities,
not positions carried forward. Several qualifying candles can occur in
a single trend; all are measured. No CUSUM sample is imposed.

Candle sizes: fixed 1, 5 and 15 minutes. The original bar-based lookback
ratios are preserved:

| Speed factor | EMA candles | Breakout candles | ER candles |
|---|---:|---:|---:|
| 0.5 | 8 | 4 | 10 |
| 0.75 | 12 | 6 | 15 |
| 1 | 16 | 8 | 20 |
| 1.5 | 24 | 12 | 30 |
| 2 | 32 | 16 | 40 |

ER thresholds: 0.2, 0.3, 0.4, 0.5, 0.6.
Noise histories: 7, 10, 14, 21, 28 prior weekday sessions.

3 * 5 * 5 * 5 = 375 configurations.
Prediction horizons: 15min, 30min, 1h, 2h. Total 1,500 comparisons.
The original reference setting is (5min, speed=1, ER threshold=0.4,
14 sessions). It has no special treatment or exemption from correction.

Linking lookbacks reduces the number of choices. It is not proof that
different lookbacks cannot be justified or that this strategy cannot overfit.

## 2. BTC session assumptions

Time calculations use America/New_York, accounting for daylight saving.
BTC trades continuously; its weekday sessions are an imposed research
convention, not actual market closures. Use Monday-Friday including holidays.
The EMA, breakout and ER use the continuous 24/7 history. Entries are allowed
on completed candles between 09:40 and 15:00 local time inclusive. Targets
must end by 15:55 inclusive on the same session.

The current session starts at 09:30. Its open is the open of the minute
starting at 09:30, which is available in the completed 09:31 minute row.
For each time of day s in the entry window, compute

    sigma_s = mean(abs(close_{d,s} / open_d - 1))

over the N prior weekday sessions, not including today. Use the same
local clock slot s in each session. The upper and lower bands are

    upper = max(today_open, previous_weekday_16:00_close) * (1 + sigma_s)
    lower = min(today_open, previous_weekday_16:00_close) * (1 - sigma_s)

This uses a gap-adjusted band even though BTC trades overnight. That is a
choice for reproducing the session strategy on BTC, not a finding.

Missing source minutes are not manufactured; incomplete time bars are marked
unavailable. The finite-window indicators and every noise-history setting
must have enough valid data. For an individual candle size, the same
observation rows are eligible for every configuration. EMA state can carry
past a missing period, but cannot provide eligible signals without a
fresh contiguous lookback warmup. Targets require exact observed endpoint
prices. Horizons can have different eligible samples owing to session cutoff.

## 3. Test (reusable directional forecast screen)

At every eligible observation, R_h = close(t+h)/close(t) - 1.
For each configuration and horizon, compute the mean R_h following +1 and
the mean after -1, excluding neutral observations and unavailable outcomes.
The statistic of interest is their difference D = mean(up) - mean(down).
It tests a positive directional association, not whether bullish entries are
profitable or bearish entries are individually profitable.

The null for each comparison is no positive difference. The one-sided,
centered circular moving-block bootstrap reproduces the mean-difference
influence approach from the existing directional predictive test.
For an observation with return r and positive signal the influence is
(r - mean_up)/count_up; a negative signal contributes
-(r - mean_down)/count_down. All other observations contribute zero.
Sum contributions by UTC calendar day, including empty days, and center
each daily series. Each resample draws random starting days, taking blocks
of 84 consecutive calendar days with wrap-around; trim the last block so
the total length matches the observed calendar span. The block duration was
fixed before seeing this study's results: twice six weeks covers the longest
28-weekday band history. It is an input, not an optimized parameter.

Use the same drawn day blocks for all comparisons, retaining their mutual
dependence and much of the temporal dependence from clustered breakouts and
overlapping outcomes. Use 4,999 draws (seed 42). Estimate each standard
error from the resampled centered differences and divide the observed and
resampled differences by that standard error. Take the maximum standardized
statistic over all testable comparisons on each resample. The adjusted
p-value is (1 + number of resampled maxima >= observed statistic) / 5000.
A comparison passes if the difference is positive and adjusted p < 0.05.
This is one family-wide correction, not an independent 5% test of each entry.

A comparison needs at least two observations per direction and nonzero
bootstrap variance to be testable; this is a mathematical minimum, not a
claim that rare signals have reliable inference. Inspect counts of each
direction and distinct signal days. The bootstrap is approximate, particularly
for rare signals and persistence longer than the block size. It does not
prove the discovery is independent of prior research or persistent across
market regimes.

## 4. Plateau selection

Within each candle size and horizon, identify fully passing contiguous
rectangular regions in the three axes (speed, ER threshold, noise sessions).
Require at least three tested values along each axis (at least 27 points).
Retain only inclusion-maximal regions. The representative is the tested
combination nearest the arithmetic midpoint of each axis, with any exact
tie resolved toward the higher value. Never pick the largest effect or
smallest p-value within a plateau. This intentionally stringent rule can
reject isolated or narrow significant regions.

The heatmaps show the effect as percentage points; green outlines mark
the adjusted significance test, dashed outlines show 2D slices of qualifying
3D plateaus, and stars indicate their selected configurations.

## 5. Removing redundant configurations

Deduplicate a plateau midpoint selected for multiple time horizons.
Compare candidate signal series at the common actual observed timestamps,
using complete-link absolute Pearson correlation threshold 0.8, with the
existing correlation filter. Retain the cluster medoid. Do not forward-fill
entry signals or insert zero observations on another candle size's schedule.
A signal constant on the shared timestamps cannot have a defined correlation;
retain it separately and mark it UNTESTABLE_RETAINED. This is a conservative
rule, not evidence that these candidates are independent.

## 6. Output and next stage

Results go to a new results/intraday_trend_<timestamp> folder:
- summary.json
- predictive_power.csv (all 1,500 rows, including untestable comparisons)
- original_parameters.csv
- parameters.csv (candidate IDs and parameter values; derive lookbacks using the table above)
- plateaus.csv
- signal_groups.csv
- signal_correlations.csv
- predictive_15min.png, predictive_30min.png, predictive_1h.png, predictive_2h.png

This is a full-development discovery screen, not out-of-sample validation.
If configurations survive, repeat the discovery inside chronological training
folds and evaluate on later folds using the same methodology. Then test
trading rules and the costs/weighting using the development period. Do not
open the original holdout for this first study.

The new research/general/signal_study.py is independent of EMA, ER, the
session and this parameter grid. It receives observation panels, parameter
axes, horizons and block length as inputs. Its directional_tests function
also accepts already-aligned numerical target panels. Specific entry rules
and study settings live in strategies/intraday_trend.py. The older persistent
forecast/trading pipeline is unchanged; neither generic OHLC stop execution
nor the full chronological selection of this new strategy is implemented yet.
No data-based study has been run in preparing this archive.

## Source description

AlgoVibes, "A Viewer Built a Day Trading Strategy I Couldn't Break":
https://www.youtube.com/watch?v=vP9YNnrftiA

The session-noise band follows the gap-adjusted convention described in
"Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)":
https://concretumgroup.com/wp-content/uploads/2026/02/Beat-the-Market.pdf
