# Donchian volatility early exits

Requires the previous Donchian volatility entry-filter update and its
dependencies. Extract into the existing project root. No existing files
or research-engine settings are replaced.

    python run_donchian_volatility_exit.py

Use --data with the original split folder if the default differs.
No holdout file is opened.

## Fixed hypothesis

Falling volatility may indicate that a trend has run out of momentum.
Test whether an early exit improves ordinary Donchian, not whether high
volatility improves entry. Compare three whole strategies:

1. Original Donchian (unchanged).
2. Donchian + Hawkes early exit.
3. Donchian + EWMA early exit.

All use the current Donchian candle family and 76-lookback search from
strategies/definitions.py, the usual long/cash execution, modeled costs,
and unchanged selection, plateau, correlation and weight-training
methodology. Reuse the same cached original baseline where possible.

Both volatility indicators are identical to the preceding entry-filter
study: fixed 15-minute time bars, 12-hour half-life, equally averaged
14- and 28-day reference-duration ratios. No volatility parameter or
exit-threshold search.

## Position rule for each Donchian signal

- A real Donchian breakout activates its usual +1 or -1 forecast,
  regardless of whether volatility is high or low.
- The usual opposite breakout changes the directional forecast.
- When the volatility ratio crosses from strictly above 1 to 1 or
  below, cancel the active forecast: set it to zero.
- Stay neutral until a new raw Donchian breakout. The unchanged historical
  breakout state cannot reopen a position on its own. A new breakout
  can enter even while volatility is low: there is no entry filter.
- A low ratio already present at entry is NOT an early exit. A new
  downward crossing must occur. If a breakout and downward crossing
  occur on the same timestamp, the exit takes priority.
- Missing volatility bars cannot trigger an exit. Only two consecutive
  valid observations can establish a crossing.

Example:

    Event                           Volatility ratio       Forecast
    Upward breakout                 0.8                    +1
    Volatility rises                1.3                    +1
    Volatility drops below 1        0.9                     0
    No new breakout                 1.4                     0
    New upward breakout             0.8                    +1

A negative forecast still maps to cash in long/cash execution.
Exit cancels the forecast, not the entire combined portfolio if other
weighted signals remain active.

Exit crossings use the completed 15-minute volatility clock, even
between two Donchian candles. The existing clock-aware strategy
interface samples the resulting state at CUSUM event times or execution
times. Left-side execution alignment retains the engine's existing lag.
No future indicator or sampled close is used at an earlier query.

## Evaluation

Run the full development walk-forward methodology for each strategy;
weight fitting remains part of that methodology. Compare the selected
weight-policy daily equity series over identical dates, against the
same original baseline. The paired Sharpe improvement test and Holm
adjustment cover the two exit variants in this comparison. They do not
correct for every earlier strategy experiment.

This is exploratory development research: the volatility parameters
were obtained from the full development period, so this is not fresh
confirmation of the entire discovery process. The previously viewed
holdout is not opened.

Results:
    results/donchian_volatility_exit_comparison_*/comparison.csv
    results/donchian_volatility_exit_comparison_*/equity.png
    results/donchian_volatility_exit_comparison_*/daily.csv

The individual engine folders contain the detailed results.
