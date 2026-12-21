# Current directional research engine — v3 development protocol

This update applies to the source audit at commit
`6b502babf6c88708872a3d1dc3ee16884d563209`.

## Run

From the repository root:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python run_engine.py --config configs/nq_inverse.py
```

Use Git to preserve previous research revisions; never recover old runner
files into the current pipeline. Existing data, environments and results
remain outside this source cleanup.

Install the base requirements if not already present. The existing native
spot weight search requires g++ with OpenMP. The raw futures execution adapter
requires pyarrow; the existing NQ session calendar provider additionally
requires pandas_market_calendars. These are not required for the NQ inverse
selection-only example.

## What is automatic

The sole current CLI takes a configuration file declaring `CONFIG`; the
same function is directly available as `research.general.run_engine`.
There are no stage-selection flags that allow a new directional strategy to
stop at the coarse screen and then trade its coarse winners.

For each expanding development fold:

1. Split its historical prefix chronologically into discovery (first 2/3),
   one full bootstrap-block embargo and confirmation. Targets cannot extend
   beyond the phase's last observation.
2. Select sampling methods on discovery only (same Pareto diagnostics,
   calibration fraction 20%, adaptive window 30 days), freeze them, and
   build the common CUSUM sample (100-day EWM, 1 volatility unit) for
   persistent forecasts. Session providers declare their own observation
   eligibility and hard deadlines.
3. Test the supplied parameter grid, representations and all declared
   horizons with centered joint circular block maxT (4,999 draws, seed 42,
   alpha 0.05, two times the longest horizon rounded up to clock-days by
   default). Positive adjusted significance is required. Binary direction
   uses conditional mean spread; continuous forecasts use twice the OLS
   slope. Sparse ternary forecasts preserve neutral states.
4. Automatically union the one-coarse-cell neighborhoods of all significant
   seeds, including their adjacent coarse points and four interior points per
   interval, using each declared interpolation rule. Deduplicate all
   effective tuples; integer interpolation may have fewer distinct points.
   Freeze all comparisons before evaluating confirmation.
5. Jointly test the entire frozen confirmation family on its later data,
   independent of batch size. Only qualifying contiguous refined plateaus
   enter selection. The existing refinement implementation requires at least
   three distinct points and width at least 0.4 original coarse intervals
   on each numeric axis. It selects coordinate midpoints, not peak returns.
6. Group redundant candidates by the existing absolute-correlation rule
   (threshold 0.8). Only confirmed representatives can reach execution.
7. For an explicitly configured execution model, simulate net costs.
   Train nonnegative weights on the existing simplex grid using 234-day
   rolling windows; average winners; record the existing 16-block CSCV PBO
   diagnostic. Select trained weights only if the existing paired
   bootstrap Sharpe-improvement test on earlier completed evaluation folds
   supports them and this fold has a successful fit; otherwise equal weights.
   No signals: cash. Do not substitute coarse winners.
8. Freeze fit, weights and policy before advancing to evaluation. Concatenate
   chronological evaluation ledgers. Record equity, Sharpe and reasons for
   every stopped or unavailable branch.

All forecast horizons, permitted contrasts, clocks, representations and
parameter-space rules are inputs. Separate long/short legs versus zero may
be included in `contrasts` and `required_contrasts` for discrete signals.
Default directional spread remains the historical primary test; a positive
spread alone does not establish a profitable short leg.

## NQ inverse example

`configs/nq_inverse.py` preserves the previously evaluated 76-point broad
grid and five resolutions; the inverse remains exploratory and uses a
two-sided maxT adjustment. It declares:

- Native row sequence: 1 market-day equivalent = 1,380 observed Last rows;
  representation sizes are 1, 5, 15, 60 and 240 native rows.
- 1, 7, 30 and 90 market-day forecast horizons.
- Fixed exclusive holdout cutoff 2023-07-28T06:50:24Z.
- Explicit market-day fold conversion: 1,008 market-day equivalents of initial
  training and 126 per evaluation fold, with 252 annualization. This is a
  declared approximation to the old four-year/six-month calendar schedule,
  not a claim that row-count equivalents are exchange sessions. Review it
  before interpreting results.
- The full 180-market-day block and embargo remain unchanged. Early folds
  can lack enough discovery or confirmation history: the engine records
  insufficient evidence and does NOT shorten the block or warm-up.
- No execution model is silently assumed. Selection runs automatically,
  but eligible signals are marked BLOCKED_EXECUTION_CONFIGURATION until
  capital, fees, margins, symbol and data are supplied.

For a **same-symbol** raw futures backtest, extend the configuration with:
```python
from research.general.futures_execution import FuturesPortfolio, FuturesSettings

# Define actual verified values for ALL arguments; do not use placeholder
# estimates as if they were measured execution costs.
CONFIG["execution"] = FuturesPortfolio(
    ledger_path="~/nasdaq_continuous/NQ/execution.parquet",
    roll_path="~/nasdaq_continuous/NQ/rolls.csv",
    settings=FuturesSettings(
        symbol="NQ",
        capital_usd=CAPITAL,
        max_contracts=MAX_CONTRACTS,
        multiplier_usd=MULTIPLIER,
        tick_size=TICK_SIZE,
        commission_per_side_usd=COMMISSION,
        extra_slippage_ticks=SLIPPAGE_TICKS,
        missing_spread_ticks=MISSING_SPREAD_POLICY,
        initial_margin_usd=INITIAL_MARGIN,
        maintenance_margin_usd=MAINTENANCE_MARGIN,
        position="long_cash",  # or explicit long_short
    ),
)
```

The adapter requires an exactly matching raw native ledger; it marks integer
contracts against raw Last closes and charges both legs of a roll. The quote
spread is a minute-close proxy, not synchronized executable liquidity. NQ signal
to MNQ execution is NOT implemented: it requires a separate causal alignment
and roll/calendar policy. Do not substitute MNQ prices by row number. Futures
training can be computationally expensive on full minute history. Full-scale
runtime and real-market fills have not been verified.

## Other configurations and scope

- `configs/btc_donchian.py`: example of the existing fractional spot cost
  model and saved BTC split. The directory can be overridden with `--data`.
- `configs/btc_intraday.py`: existing BTC session/stop rules through the same
  selection orchestrator and a separate session ledger; explicit real-clock
  forecast deadlines. Session strategies currently require their real
  session clock; a market-sequence session adapter is not yet implemented.
  The supplied BTC session ledger has NOT been verified on historical BTC.
- Historical Hawkes volatility association / specialized volatility exit
  experiments are not generic directional plugins. Their historical runners
  and research implementations are in Git history; strategy formulas are
  retained, but not claimed to be fully migrated.
- Final holdout execution is deliberately disabled in this version. All
  development is exploratory, especially the inverse signal chosen after
  seeing prior data. A frozen-policy holdout runner remains future work.
- The archive does not include any real market data. Tests are synthetic
  plus historical regression tests. No results of real-market NQ/MNQ
  walk-forward execution are claimed.

## Results and provenance

Each timestamped results directory has manifest.json (data hash, cutoff,
protocol, source identities, execution model), per-fold discovery.csv,
refinement_plan.csv, confirmation.csv, parameter JSONs, plateaus.csv,
signal_groups.csv and selection_summary.json where applicable; complete
fold_summary.json and root summary.json always describe outcome. Market-day
indices are internal coordinates; fold reports map boundaries to actual UTC.
When execution is configured, daily.csv and equity.png record development
results. No prior result cache is reused. Historical CLI paths have been removed from active source. Use the saved
pre-cleanup Git commit for exact historical reproduction. The data builder
`build_nasdaq_series.py` and coverage diagnostic `audit_nasdaq_coverage.py`
remain upstream utilities; neither can select a strategy.

Selection reports include elapsed seconds by stage (grid validation, sampling,
observation construction, inference, refinement planning, plateau geometry
and clustering), plus per-fold and overall wall-clock timings. These are
diagnostic only; the inputs, statistical gates and output selections are
unchanged. A selection-only run without explicit execution configuration
still cannot produce a futures backtest.

## Verification

Run the test suite from repository root. The suite contains 34 tests, including migrated regression checks against
the current public pipeline covering automatic positive selection and cash
fallback, frozen refinement across different confirmation data, market-row
targets, holdout exclusion, joint-batch invariance, sparse numerical parity
with the prior test, session selection, config construction, actual C++ spot
weight fit/PBO and synthetic raw futures roll and ruin accounting. Synthetic
test horizons/draw counts are intentionally short; they are not production
protocol changes.
