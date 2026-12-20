# Automatic parameter refinement — NQ intraday trend

This update adds the missing local fine-grid study to the existing generic
directional predictive screen. It does not replace the original strategies,
data construction, bootstrap, trading engine, or holdout procedure.

## Install and run

Requires the preceding NQ and intraday trend study updates (including
`run_nasdaq_intraday.py`, `run_intraday_trend.py`, the shared strategy and
forecast-validation module). Extract this archive into the existing repository,
allowing it to replace the two files it includes with existing paths.

From the project directory, with the same virtual environment as the NQ screen:

```bash
python run_nasdaq_refinement.py
```

Defaults to the same NQ continuous CSV and exclusive holdout boundary
(2023-07-28T06:50:24Z) as the NQ coarse study.
For a different already-defined research split, the runner accepts
`--data`, `--cutoff`, and `--output-dir`. Do not change the NQ cutoff
in response to results.

Regression tests:

```bash
python -m unittest discover -s tests -p test_parameter_refinement.py
```

## Procedure

1. **Discovery.** Start with exactly the original parameter grid: 1, 5 and
   15-minute candles; five values of each of the linked speed, ER threshold
   and prior-session noise-history axes. Use the original four forward
   return horizons. Run the same 1,500 directional comparisons on the
   earliest two thirds of development history (by calendar duration).
   A hypothesis is the positive difference between average future returns
   following bullish and bearish forecasts. This is not a separate
   test of each direction versus unconditional returns.
2. **Plan.** For every significant discovery configuration, take its own
   coarse grid coordinate and the immediately adjacent coarse value on
   either side, where present. Do this on every numeric axis. Insert
   four intermediate values per original interval, linearly by default
   (geometrically for an axis declared logarithmic), rounding integer
   parameters and removing duplicates. Take the Cartesian product of
   these ranges. Combine overlapping neighborhoods without duplicates.
   Keep the representation and return horizon of each passing seed.
   No search beyond the original boundaries and no manual selection.
   The NQ expanded axes have 21 speeds, 21 ER thresholds, and 18 distinct
   integer session-history values, but only selected local neighborhoods
   are tested. The linked lookback periods remain linked.
3. **Confirmation.** Freeze that plan. Leave an 84-calendar-day gap after
   discovery (one original bootstrap block), then test the planned
   family on the remainder of development data. Use earlier history
   to initialize causal indicators; only later observations with
   completed forward endpoints enter the confirmation tests. Both stages
   retain the original one-sided centered circular block bootstrap:
   4,999 draws, seed 42, block length 84 days, alpha 0.05. Every
   testable hypothesis is included in one max-statistic family within
   its stage. In confirmation, batches reuse the same day calendar and
   random draws, and the per-draw maximum across all batches is used
   for adjustment. The p-values from separate batches are not treated
   as final. Earlier coarse settings are included in each provider
   batch to preserve the common warmup; unplanned coarse hypotheses
   do not enter the confirmation family.
4. **Plateaus.** For each representation and horizon, find every maximal
   contiguous rectangular region in which all cells pass confirmation.
   Each axis must contain at least three distinct parameter values and
   span at least 0.4 original coarse intervals in normalized grid
   coordinates. This guards against integer rounding making a cluster
   artificially small. Untested cells cannot count as passing. Take
   the tested value nearest each axis midpoint; do not select by the
   largest effect or smallest p-value. Different horizons can support
   the same selected configuration. Group redundant midpoint signals
   with the existing correlation filter on shared timestamps, using
   the confirmation observations only.
5. If no coarse discovery seed passes, stop. If none of the resulting
   fine regions is a confirmed plateau, stop. Do not retry on the same
   confirmation period by loosening rules, changing the split, or
   choosing the best isolated result.

### Why use a separate confirmation period?

The original Donchian refinement principle was to investigate neighboring
lookbacks instead of relying on a single favorable parameter. The automated
Donchian grid used four interior points per interval. This update generalizes
that resolution to locally planned multidimensional grids rather than
blindly evaluating every fine-grid combination.

A new grid selected from a result is itself a data-dependent decision.
Retesting those chosen regions on the same sample and adjusting only for
the resulting smaller family would not account for that adaptive choice.
The separate chronological development periods reduce this problem. The
84-day gap does not guarantee independent observations; the previous coarse
study already inspected the whole development sample, so this is not fresh
independent validation. The reserved holdout is not used. Later outer
walk-forward testing is still necessary before treating a signal as usable.

The minimum three-point plateau now applies on the **refined** grid;
its physical span is not the former three-coarse-point requirement.
This is intentional, and the width rule is recorded in summary.json.
There is one refinement round, not repeated zooming until something passes.

## Outputs

Results are stored in a new `results/intraday_trend_nq_refined_...` directory.

- `summary.json`: dates, bootstrap settings, rules, tested-family counts,
  significance counts, status, plateau and representative counts.
- `discovery.csv` and `discovery_plateaus.csv`: coarse discovery results.
- `refinement_plan.csv`: every planned representation/horizon/parameter tuple,
  with original-coarse flag. Written before confirmation.
- `confirmation.csv`: all planned fine/coarse confirmation comparisons,
  group counts, effects, standard errors, globally adjusted p-values,
  and explicit not-testable reasons.
- `plateaus.csv`: confirmed rectangular boundaries, minimum widths,
  and midpoint representatives.
- `parameters.csv`, `signal_groups.csv`, `signal_correlations.csv`: parameter
  mapping and redundant-signal grouping.
- Discovery heatmaps and local confirmation heatmaps: green means statistically
  significant, dashed boundaries identify plateaus, stars are midpoint
  parameters, gray confirmation cells are unavailable or untested.

## Engine interface

`research/general/parameter_refinement.py` is generic. Pass a `StudySpec`
and a `RefinementSpec` to `run_refined_study`, together with the training
prefix. Numeric grid spacing, domain constraints, horizons, observation
schedule, indicator functions, and bootstrap settings are all inputs.
The NQ strategy defines its interpolation rules in `refinement_spec()`.
The generic statistics module received only optional fixed-calendar and
null-maximum outputs for batching; default behavior is unchanged.
The runner and plots are NQ-specific. Other strategies can opt in by
declaring their own rules and using the generic entry point; the old
Donchian/Hawkes runners and the older coarse-only runner are not silently
modified. The engine is ready for calls inside future chronological fit
folds; this archive does not implement a new trading walk-forward or
weight-training runner.

## Validation

Six regression tests cover interpolation, integer parameters, edge and
overlapping neighborhoods, rectangle selection versus the old exhaustive
algorithm, joint max-statistic batching versus the monolithic calculation,
chronological synthetic end-to-end testing (including no-seed handling),
and common eligibility on the NQ provider using synthetic minute data and
session calendars. The actual local NQ CSV is not included in the archive
and was not available to execute here.
