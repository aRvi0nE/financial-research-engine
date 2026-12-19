# Volatility-matched final Donchian pipeline

Extract the update into the same project directory as run_engine.py
and research/general/. This updates only the execution specification
and simulator, adds the volatility-matching runner, and leaves the
strategies, statistical methodology, and historical result files intact.

    source .venv/bin/activate
    python run_volatility_scaled.py --reuse-legacy --long-borrow-apr 0.06 --maintenance-margin 0.10

The configured default must be the original, non-degrading Donchian
strategy to use the original binary forecast cache. The existing
run_engine.py DATA setting supplies the original data split; use --data
if it has been moved. The original full walk-forward and holdout
fold caches must both remain present and unchanged.

This is the equal-weight, six-month updating long/cash research
pipeline, not the earlier Carver-weighted three-signal combination.
No predictive-power tests, plateau choices, correlations, or weight
optimization are repeated when --reuse-legacy is supplied.

1. Reproduce the unlevered development equity from the original cached
   forecasts. Measure the standard deviation of daily simple returns
   (annualized with sqrt(365)), including cash days and the initial
   equity of one.
2. Divide unlevered buy-and-hold volatility by unlevered strategy
   volatility. Freeze this single exposure multiplier before reading
   the holdout partition.
3. Multiply the original minute-by-minute position targets, then
   repeat execution with the same 0.105% transaction cost per side
   and 5 percentage-point position change threshold. Borrow cash only
   when target exposure exceeds capital. Repeat this on both original
   evaluation periods with the same leverage multiplier.
4. Save comparison graphs, daily equity, and a summary of realized
   volatility, Sharpe, return, daily-close maximum drawdown and
   any simulated maintenance liquidation. Results are saved in
   results/volatility_matched_*/. Separate underlying execution outputs
   are also saved by the general engine.

The multiplier is a volatility estimate, not guaranteed exact realized
volatility, and is not optimized for return or Sharpe. The development
comparison is retrospectively scaled using its own volatility; only
the subsequent holdout uses a multiplier fixed beforehand in historical
time. That holdout has previously been inspected. This remains a
historical diagnostic and not independent confirmation.

The assumed 6% long borrowing APR and 10% maintenance margin are
illustrative constants carried forward from the prior experiment,
not verified venue terms. The model accrues interest on actual borrowed
cash over elapsed time, checks maintenance at observed closes, and stops
trading after liquidation. Intraminute liquidation, historical funding,
actual exchange margin and liquidation fees are not modelled.
