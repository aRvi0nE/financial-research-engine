# Financial Research Engine — strategy-independent interface

## Install

Extract this ZIP into the existing project root (where main.py and research/ are).
It adds run_engine.py, research/general/, strategies/definitions.py, and this
file. It does not overwrite your original studies, results, or base modules.
Activate the existing WSL environment:

    source .venv/bin/activate

The package uses the existing requirements: numpy, pandas, matplotlib.

## Run the old strategy without repeating the research

Your previous periodic Donchian selection used equal weights and binary
forecasts, with a long/cash target. The legacy adapter can reconstruct signed
targets exactly from those targets, provided the old files are unchanged.

First verify the old long/cash result:

    python run_engine.py --stage development --reuse-legacy
    python run_engine.py --stage holdout --reuse-legacy

The first command should reproduce Sharpe approximately 0.9149 vs 0.4503.
The second should reproduce -1.0811 vs -0.6944, if the original files and
completed fold caches are the same as the prior reports.

For long/short, explicitly supply the short borrowing APR and maintenance
margin as decimal fractions. Replace APR and MARGIN below with your chosen
assumptions for the instrument/venue (do not enter the literal placeholders).

    python run_engine.py --stage development --reuse-legacy --position long_short --short-borrow-apr APR --maintenance-margin MARGIN

Once the assumptions are fixed, use the holdout stage for the same execution
policy. The old BTC holdout has already been viewed, so it is not a new
independent test. Do not select the position policy or its costs using it.

If previous caches are absent or metadata differs, omit --reuse-legacy to
rebuild forecasts. This is the slow path, not the default recommendation for
comparing the two position policies on the existing Donchian research.

## A new strategy or asset

Edit DATA and STRATEGY in run_engine.py. DATA may be a raw CSV, single CSV
ZIP, or original engine run directory containing summary.json, train.csv,
test.csv. Raw data uses the existing chronological 80/20 split. For extending
the same research on new data, supply --cutoff to keep the boundary fixed.
Numerical timestamp columns require --timestamp-unit. Binance open_time_us
is already handled by the existing loader. timestamp must mean the time a
close becomes available, not the open time of that candle.

Define a new function that accepts completed sampled closing prices and one
parameter setting, and returns a pandas Series with the exact same datetime
index. Forecast values range from -1 (fully bearish) to +1 (fully bullish),
with 0 neutral. NaNs are only for initial warm-up. The function must be
causal: no backward fill, future returns, centered windows, whole-sample
normalization or statistics calculated on future observations.

For example, the included moving_average_spec is illustrative, not tested
or claimed profitable. In run_engine.py:

    from strategies.definitions import moving_average_spec
    DATA = "my_asset_1m.csv"
    STRATEGY = moving_average_spec(
        parameters=("12h", "24h", "48h", "96h", "192h"),
        coordinate_hours=(12, 24, 48, 96, 192),
    )

Or specify a different forecast and its parameter grid using StrategySpec
and ParameterSweep. Parameters can be numeric values, durations, or tuples.
Coordinates define the ordered distance used to identify a plateau's middle.
Use separate ordered sweeps for separate parameter families. All of them
are tested together; no arbitrary ordering of unrelated parameters.

    python run_engine.py --stage development

Changing only execution inputs reuses cached individual forecast scores.
Changing the strategy, parameters, source data, or protocol creates a new
research cache. Keep custom strategy definitions in Python source files.
Increment the StrategySpec version when an external helper or data dependency
changes. A new stage has its own forecast cache and does not reuse forecasts
fit on later data.

## Separation of responsibilities

1. **Strategy:** forecast strength (not a position).
2. **Research:** sampling ranking, volatility CUSUM events, 1/7/30/90-day
   future returns, the existing circular 180-day block bootstrap with
   correction for the entire parameter family, plateau selection (at least
   three consecutive adjusted p < .05 and positive effect), middle tested
   parameter, absolute forecast-correlation grouping at 0.8, equal weights.
3. **Execution:** take the selected forecasts, map to target position,
   simulate trades and costs. Long/cash averages max(forecast, 0), while
   long/short averages forecast. For two signals [+1,-1] this means 50% long
   for long/cash and flat for long/short. A fold with no approved forecasts
   explicitly holds cash in both policies.
4. **Chronological evaluation:** repeat research on past data, execute
   over the next six-month period. Development uses a four-year initial
   prefix and complete six-month folds of original training data only.
   Holdout begins with the entire original training partition and updates
   every six months using earlier observations only, retaining the final
   partial period. All folds share a single self-financing account.

Binary forecasts use the exact previous conditional-return bootstrap. For
continuous forecasts the tested effect is twice the fitted return-versus-
forecast slope, using the same centered influence and block bootstrap.
For +1/-1 forecasts this effect is exactly the bullish minus bearish mean
return difference. A positive effect is evidence of relative directional
information, not necessarily evidence of negative absolute returns during
bearish forecasts. Only execution evaluation estimates performance after
costs. The research method does not optimize the execution policy.

The current execution settings retain the existing 0.105% transaction cost
per side and 5 percentage-point rebalancing threshold. No extra long
leverage. Short exposure is capped at 100% of equity at target rebalancing;
price movements can change actual exposure. Short borrow cost is charged on
the previous observed short notional over elapsed time. The short model is a
simplified collateralized spot borrow model; liquidation is checked at each
observed close, with no intrabar liquidation, real exchange margin schedule,
perpetual funding, cash interest, or venue-specific execution. Actual short
availability, financing, margin and slippage need separate verification.
Any liquidation stops the simulated account; uncovered loss is reported.
This isn't a live trading or exchange liquidation simulator.

The supplied interface supports single-asset directional forecasts calculated
from completed close bars; not arbitrary nonlinear probability forecasts,
arbitrary multi-dimensional optimization surfaces, multi-asset strategies,
or signals that require other candle fields/order-book inputs. The predictive
test still requires exact future timestamps on all four horizons. Market
closures or missing data can reduce common events; the engine does not
silently change the horizon definitions. A historical causality check compares
selected training forecasts with forecasts from the extended price history,
but cannot prove a user-supplied strategy is causal in all circumstances.

## Results

The terminal prints the separate results directory under results/general_*.
Each execution has an equity.png, daily.csv and summary.json. The forecast
cache is separate and contains per-fold selection reports, tested forecasts,
significance results, plateaus, and correlation groups. Both long/cash and
long/short use the same selected forecasts when using the same research
cache. Share the output equity graph and summary if you want to inspect a run.

## Matched-window signal degradation

This update adds the degrading Donchian strategy:

    python run_engine.py --strategy degrading --stage development

Each actual close-only breakout (including a new breakout in the same
direction) resets the forecast to +1 or -1. Let H be 1, 7, 30 or 90 calendar
days. Full strength is maintained for H days after that breakout, then
decreases linearly to zero at age 2H. Before the first valid breakout,
the forecast is unknown. The clock uses elapsed UTC time, even between
irregular activity bars. At a CUSUM event, use the most recent breakout
known at that timestamp. At execution, use only strictly prior completed
bars. No future returns enter the forecast.

Each of the four decay sweeps has the existing 76 lookbacks. The H-day
forecast is tested only against H-day future returns from the CUSUM event.
That makes at most 5 x 76 x 4 = 1,520 modified comparisons across the
complete search family. Constant or unavailable forecasts are marked
untestable. All four forward returns must still be known for every
common training event; the 180-day bootstrap and 4,999 draws are unchanged.
The original binary forecasts are tested separately on the same events
(up to 1,520 reference comparisons, with their own full-family correction).
A candidate enters plateau selection only if BOTH original and degrading
forecasts have a positive effect and corrected p < 0.05 at the matching
horizon. The two tests use the same observations and are not independent
confirmation. This does not claim one single joint correction across both
strategy families or across past research studies.

The rest of the selection process is unchanged: at least three consecutive
eligible lookbacks within one decay sweep, midpoint, correlation filtering,
equal weights, six-month chronological evaluation, and original costs.
This run requires fresh research, so do not pass --reuse-legacy. It uses
only the training partition by default. No changes were made to old results.

After the forecast run is complete the same selected forecasts can be
replayed with signed positions, without repeating predictive testing:

    python run_engine.py --strategy degrading --stage development --position long_short --short-borrow-apr 0.06 --maintenance-margin 0.10

Those short APR and margin inputs are the same provisional assumptions
as the preceding research comparison, not verified venue terms.

The engine now supports optional matched-horizon sweeps, optional
reference-forecast gates, and optional clock-aware forecast callbacks.
Ordinary StrategySpec configurations without these options retain the
previous all-horizon test and forecast-as-of-bar alignment. Updated code
identities intentionally invalidate prior general/ forecast caches; the
original binary Donchian legacy cache remains replayable.
