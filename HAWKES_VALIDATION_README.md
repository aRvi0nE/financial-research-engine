# Hawkes validation

Extract into the existing project (requires the Hawkes study and plateau
update). Run:

    python run_hawkes_validation.py

Uses the newest completed Hawkes results folder. To select a different run,
use --run-folder results/hawkes_volatility_... . If the original saved
training split has moved, use --data with its folder. Do not pass test.csv.

## Correlation filtering

Use the existing plateau midpoint rule, separately for each future
volatility window. Deduplicate identical configurations. Calculate absolute
Pearson correlation of their predictor values on the same fitting CUSUM
events; merge clusters only if all cross-cluster correlations are at least
0.80. Use the configuration with greatest mean absolute correlation inside
its cluster (ties: original parameter grid order). This does not select
the historically best performer.

The full-training correlation output is descriptive. It is not reused to
select indicators for earlier validation periods.

## Forecast comparison

Use the existing expanding chronological protocol: four years of initial
history followed by complete six-month validation periods within the
original training partition. At each fold, repeat the original 1,360
association tests, rectangular plateau analysis and correlation filtering.
Reuse the saved causal indicator/target matrix. No future target may cross
a fitting boundary. All four horizons use the same event rows; leave out
events in the final seven days of each evaluation period to ensure even
the longest target finishes inside that period.

For each horizon, standardize the remaining Hawkes indicators using their
fitting-sample means and standard deviations and average with equal weights.
Fit a single nonnegative-slope linear calibration to convert the resulting
score into the actual forecast units (future RMS / past fourteen-day RMS).
Calibration is not individual indicator weight training. Predictions are
floored at zero. No leverage, trading, Sharpe optimization or price
direction is involved.

Conventional baseline: square the same past event-aligned five-minute log
returns, compute their exponentially weighted mean, take its square root,
and divide by the exact same past fourteen-day RMS. Use the same seven
half-life choices as Hawkes. For each horizon and fold, select the EWMA
half-life with lowest fitting-period squared prediction error, using the
same linear calibration. This gives the conventional benchmark a fair
chance to adapt to the data. Both methods have their fitted calibrations
frozen during evaluation. If no Hawkes plateau qualifies in a fold/horizon,
use the conventional forecast in its place; do not omit those observations
from evaluation.

Compare paired squared forecast errors (lower MSE is better) aggregated
across the evaluation events. Test positive mean error reduction relative
to EWMA with 4,999 centered calendar-block bootstrap draws, 112-day blocks
and jointly adjusted p-values across the four horizons. These are
approximate dependence-aware tests: the validation history has relatively
few long blocks, and we have already examined the broader development
period. No claim of independent final confirmation is made. The original
reserved test partition remains unopened.

## Results

Inside the original Hawkes study folder, validation/ contains:
- correlation_groups.csv: full-training cluster membership/representative.
- correlation_full_training_*.csv: full-training correlation matrices.
- fold_correlation_groups.csv and correlation_<fold>_*.csv: fitting-only
  cluster choices/matrices.
- forecast_comparison.csv: pooled paired MSE comparison and adjusted p-values.
- fold_results.csv: per-fold choices and errors.
- validation_forecasts.csv: aligned forecasts and actual values for auditing.

Send forecast_comparison.csv and correlation_groups.csv. Keep the others
for debugging and reproducibility.
