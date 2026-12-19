# Automatic weight training and comparison

Install over the existing WSL project, after the strategy-owned sampling
interface update. Save your existing code with Git before extracting.
This archive changes three files in research/general/ only; it does not
replace run_engine.py, any strategy definition, the forecast-selection
engine, data, or previous results.

From the project directory, with your existing virtual environment active:

    python run_engine.py --stage development

No strategy-file changes are required for weight training. The usual candle
grid set in strategies/definitions.py is respected. The current CLI calls the
new public run_engine() automatically. A Python API caller can pass
weight_training=False to retain the original equal-weight-only execution.
The earlier --reuse-legacy option has only already-combined target arrays,
not individual forecasts, and remains an explicitly equal-weight replay.

## Weight fitting

For each six-month evaluation fold, after sampling, predictive screening,
plateau and correlation selection on its historical fitting prefix:

1. Reconstruct the surviving forecasts on the historical minute prices,
   using strictly earlier completed bars for execution. Check against the
   saved event forecasts. Use only complete UTC calendar days after all
   signals are ready and before the forecast-selection cutoff.
2. Enumerate nonnegative weights that sum to one. For two signals this is
   the 1% grid (101 candidates), for three the original 1% grid (5,151).
   With more signals, lower the resolution just enough that the complete
   grid does not exceed 5,151 candidates. This cap is a new computational
   choice rather than a statistical threshold.
3. For each candidate, backtest continuously, with the modeled costs and
   the same 5% position threshold (or the configured threshold). Optimize
   net daily Sharpe in every overlapping 234-calendar-day window, advancing
   one day each time, as in the earlier direct weight search. Average tied
   winners and then average the resulting weight vectors across windows.
   No borrowing to increase long exposure during weight calibration; the
   configured short borrowing fee/margin applies for long/short. A candidate
   with a liquidation is ineligible from its liquidation day onward.
4. Zero or one signal, fewer than 234 complete calendar days, or no valid
   weight-fit windows: use equal weights (cash if zero signals).

## Honest weight policy comparison

Track two continuous shadow portfolios on the SAME chronological evaluation
periods: always equal weights and always fitted weights (equal fallback
when fitting is unavailable). They use the identical selected signals,
identical costs and evaluation dates, so their difference isolates the
weight allocation policy. They carry holdings between folds. The weight
fits cannot see the respective fold's evaluation prices.

For the actual development portfolio, at the beginning of each six-month
fold, use fitted weights only if the fitted shadow's NET Sharpe is strictly
higher than the equal shadow's on previous completed periods, and there
has been at least one fitted fold to compare. Otherwise use equal weights.
The first fold necessarily uses equal weights. There is no optimization
of the comparison threshold or additional significance test; this is a
descriptive historical choice rule and can still be wrong.

For any later holdout command, finish the corresponding development
comparison first. Choose the policy using the complete development shadow
performance, then keep that policy fixed during the holdout. Forecasts
and numerical weight vectors continue to be fitted chronologically, but
the choice between equal and trained uses no holdout results. The historical
BTC holdout has already been viewed and is not fresh independent evidence.

If applying leverage later, the gate and weight fitting remain at unlevered
targets under the same position policy. Only the deployed account is
scaled; the two shadow portfolios in the comparison remain unlevered.

## Results and dependencies

The usual summary.json, daily.csv and equity.png are provided in a separate
weight_training output directory inside the original forecast run. It also
contains weight_comparison_daily.csv, weight_decisions.csv and each fold's
weights.json and weight_windows.csv. The usual daily.csv remains compatible
with the volatility-scaling reader (strategy, buy_and_hold). The summary
records both comparisons and the chosen policy. The original prediction
cache is reused when its identity is unchanged, and the original equal-
weight result remains available.

Needs g++ in WSL for the heavy rolling-weight search (as before). Install
only if missing: sudo apt install g++. Python package dependencies unchanged.
The search can take substantial CPU time, particularly when many candidates
are simulated over millions of minute observations. The worker is compiled
locally once per run if a new weight search is needed.

Python and C++ syntax have been checked. No research runs, simulations, or
runtime/financial correctness tests were executed in preparing this update.
