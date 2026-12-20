# Donchian volatility entry filters

Extract into the existing project after the Hawkes study, plateau and
validation updates. The existing engine, weight training and Donchian
files are not replaced. Run:

    python run_donchian_volatility.py

Use --data with the original split folder if the default path differs.

## Fixed entry rule

Use the current configured original Donchian lookback grid and candle
family in strategies/definitions.py for all three variants. The script
prints the selected candle family. Use the existing default long/cash
execution, costs, weight fitting and weight-policy significance test.

The volatility filter always uses fixed UTC 15-minute OHLC bars,
independently of the Donchian sampling representation. Both variants use
a 12-hour half-life and reference durations of 14 and 28 days, taken from
the two distinct Hawkes correlation representatives. Combine the two
ratios with equal weights without fitting additional volatility weights.

- Hawkes: the existing range/ATR exponential filter.
- EWMA: square root of the exponentially weighted mean of squared
  15-minute log returns, divided by the RMS of returns over the preceding
  14 or 28 days (exclude the current return). This is a matched-duration
  comparator, not the previously optimized standalone EWMA forecast.
- Entry gate: mean of the two ratios strictly above 1.0 at the breakout.
  No threshold search. NaN/unavailable volatility blocks entry.

At each raw Donchian breakout, consult the latest fully completed
15-minute volatility bar available at that exact timestamp. If the
gate is closed, no new position is opened. A later same-direction
breakout can enter if the gate opens. Once in a position, falling
volatility alone does not close it. Opposite breakouts always end the
previous directional position, even when the new direction is rejected.
A rejected direction is neutral (zero), not an artificial short.
The general engine handles execution with its existing one-observation
lag. Only entry filtering is tested; volatility exits are a distinct
hypothesis, intentionally excluded.

No clock or forecast test is modified. The indicator time series is
passed into the strategy as a causal auxiliary input. Every value uses
only data through its completed bar; the gate's hash is included in the
strategy version so cached data cannot silently carry over.

## Evaluation

All three variants use the original development partition, same
chronological folds, CUSUM procedure, predictive significance correction,
plateau and correlation selection, and existing weight training/PBO/
significance policy. Compare the resulting net Sharpe ratios and equity
curves on the exact same days. The two comparisons of Sharpe improvement
against original Donchian use the existing paired block bootstrap with
Holm adjustment for two comparisons.

This is exploratory development research. The fixed volatility
parameters were identified using the full development sample. Therefore
the development comparison is not an independent walk-forward validation
of the entire parameter-discovery process. The original holdout is not
opened; past Donchian holdout results have already been viewed.

## Results

A new results/donchian_volatility_comparison_* folder includes:
- equity.png
- comparison.csv: net Sharpe and paired improvement significance
- daily.csv: identical-date daily equity comparison

The individual engine result folders retain their original complete outputs.
