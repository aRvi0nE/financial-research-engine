# Directional research engine — v3 protocol and implementation history

**Start here:** [README](README.md) · [Architecture](docs/architecture.md) ·
[Data/operations](docs/data_and_operations.md) · [Development findings](docs/research_findings.md).

This document preserves the chronological implementation notes. Sections added
later supersede earlier details where they explicitly amend them (notably the
RAM-aware worker limit, permitted funding mark proxy and fold/ledger recovery).
Historical statements about unavailable market data or unmeasured runtime refer
to the development executor at the time, not the subsequent local market runs
summarized in the findings. No final holdout evaluation is implemented here.

The original update applied to the source audit at commit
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

Install the base requirements if not already present. The native
spot weight search and futures execution require g++ with OpenMP. The raw futures execution adapter
requires pyarrow; the existing NQ session calendar provider additionally
requires pandas_market_calendars. The NQ selection-only example needs neither the parquet reader nor the session calendar.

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
   eligibility and hard deadlines. For a panel strategy explicitly configured
   with holding-time horizons, the first 20% of discovery (the existing
   calibration fraction) instead calibrates durations and freezes a horizon
   grid before discovery inference; see the crypto section below.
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

For the NQ development backtest, the supplied configuration uses the original
selection inputs unmodified and adds explicit hypothetical execution settings:

```bash
python run_engine.py --config configs/nq_inverse_backtest.py --reuse-selection latest
```

Use a specific results directory instead of `latest` to pin the input; the engine
prints the selected compatible folder. Omit `--reuse-selection` to run the entire pipeline from scratch. Explicit
reuse accepts a completed selection-only run with matching input data hash,
exclusive cutoff, protocol, strategy, fold schedule and audited code identity.
It checks the inference family, rebuilds refinement geometry, reconstructs the
confirmation features at plateau midpoints and verifies grouping. It does not
rerun cached bootstrap tests. Cached files are trusted local artifacts; old
runs do not contain a cryptographic digest of every table. This route currently
supports persistent strategies without a separate reference gate. Any mismatch
is an error, not permission to change criteria.

The research benchmark starts at $250,000, is limited to one whole NQ
contract (long, short or flat), uses $2.50/side assumed commissions and one
additional tick of slippage, and charges half the measured positive spread
per side. Where unavailable, an assumed total eight-tick spread is used.
Initial and maintenance margin are fixed hypothetical $30,000/$25,000.
These are not verified broker terms, historical margin data or an account
recommendation. Equity is normalized to 1 at the start; the benchmark
uses one long NQ under the same execution model. Raw contracts may roll,
and the holdout remains sealed. All prior weights and current weights are
still computed using integer contract positions; one-contract rounding can
turn weak combined forecasts into cash.

For another **same-symbol** raw futures backtest, declare the configuration with:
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
  plus historical regression tests. This original audit did not include
  real-market NQ/MNQ walk-forward execution results; later local NQ
  development results are recorded in the findings.

## Results and provenance

Each timestamped results directory has manifest.json (data hash, cutoff,
protocol, source identities, execution model), per-fold discovery.csv,
refinement_plan.csv, confirmation.csv, parameter JSONs, plateaus.csv,
signal_groups.csv and selection_summary.json where applicable; complete
fold_summary.json and root summary.json always describe outcome. Market-day
indices are internal coordinates; fold reports map boundaries to actual UTC.
When execution is configured, daily.csv and equity.png record development
results. By default all stages run; an explicit, validated selection-only source can be reused as documented above. Historical CLI paths have been removed from active source. Use the saved
pre-cleanup Git commit for exact historical reproduction. The data builder
`build_nasdaq_series.py` and coverage diagnostic `audit_nasdaq_coverage.py`
remain upstream utilities; neither can select a strategy.

Selection reports include elapsed seconds by stage (grid validation, sampling,
observation construction, inference, refinement planning, plateau geometry
and clustering), plus per-fold and overall wall-clock timings. These are
diagnostic only; the inputs, statistical gates and output selections are
unchanged. A selection-only run without explicit execution configuration
still cannot produce a futures backtest.

## CPU resource policy

The initial parallel runtime selected roughly half the visible logical CPU count,
capped at 8 workers (later bounded by RAM; see Bounded-memory runs below) (8 on a Ryzen 7 2700X with 16 logical CPUs). Override with
`--workers N`; `--workers 1 --no-shared-computations` provides a fresh
serial comparison. The resource settings appear in the manifest, not in the
statistical protocol. The direct Python API remains serial unless called
inside `research.general.runtime.runtime(workers=N)`. The process pool is
spawned lazily and reused across directions and folds; independent per-asset
holding diagnostics, observation construction and execution intents use
ordered tasks when sufficiently large. Only single-asset inputs are sent
to workers; outstanding tasks are limited to worker count and observation
output buffers have an additional approximate 384 MiB in-flight budget.
The full observation panel can still be large; this is not a hard system
RAM limit. Small jobs stay serial. Native OpenMP settings are not overridden.

Threshold-independent entry states are computed once per lookback and
discovery panels are freed before confirmation. Bootstrap block starts are
shared exactly as in the original seeded algorithm; NumPy vectorized batches
use bounded temporary arrays and a thread pool. All batch maxima are reduced
before testing significance; separate worker p-values are never combined.
Chronological folds, portfolio cash accounting, and the final weight-policy
decision remain sequential because of dependence on earlier states. Neither
the number of bootstrap draws, grid, horizon plan, signal definitions, clocks,
costs nor significance screens change. The parallel-runtime update itself did not expand the candle resolution grid;
the separate configured multiresolution experiment below does.

## Verification

Run the test suite from repository root. The suite includes migrated regression checks against
the current public pipeline covering automatic positive selection and cash
fallback, frozen refinement across different confirmation data, market-row
targets, holdout exclusion, joint-batch invariance, sparse numerical parity
with the prior test, session selection, config construction, actual C++ spot
weight fit/PBO, synthetic raw futures roll and ruin accounting, native-versus-Python replay parity, and verified selection reuse versus fresh execution. Synthetic
test horizons/draw counts are intentionally short; they are not production
protocol changes.

## Synchronized crypto residual study (new panel route)

```bash
python run_engine.py --config configs/btc_residual.py
```

This first study is a new strategy/protocol configuration, not a result-driven
alteration of the earlier Donchian or NQ tests. The current multiresolution config loads only complete native
5-minute bars ending strictly before 2025-07-03 UTC from the USDT perpetual archive
(`~/crypto_raw/um_klines_1m`); the cutoff accommodates complete development folds
under the existing four-year/six-month schedule. The local development-only
panel cache is keyed by source file metadata, reader code, frequency,
universe configuration and time boundaries.
No missing candles are filled; the 1m data are streamed in bounded batches.
BTC and each alt use synchronized UTC 5min, 15min, 30min, 1h, 4h and 1d
candles, rather than independently generated CUSUM or volume bars. The eligible universe is selected from the 30
highest prior-30-day quote-volume assets with at least 85% hourly history,
re-ranked at UTC midnight. BTC is excluded as an alt.

All experiment-specific settings (representation grid, native frequency, the
two parameter axes, rolling beta/score history, benchmark and universe rules)
are explicit constructor inputs in configs/btc_residual.py; the strategy
module no longer supplies experiment defaults. Change those settings in the
config, not the strategy logic. The native frequency must divide every
representation and the universe frequency. Lookback remains measured in
representation bars; e.g., three 5-minute bars versus three daily bars.
Each of the six representations has the original 16 coarse settings (96
representation/parameter combinations before adaptive horizons and contrasts).

The liquidity universe still uses complete 1h bars, not 5min volume history.
The loader computes the previous-days rank for all instruments on that
clock, then streams the fine candles for only the union of instruments ever
eligible within the development prefix, plus BTC. Earlier folds still use
their own strictly causal daily eligibility flags: scanning the entire
development prefix only avoids allocating unused columns, does not permit
earlier trading on a later ranking. The flags are included in the panel
hash. Higher-frequency aggregation uses only complete minute bars; a
coarser representation requires all of its native bars. Memory-mapped
minute accumulators and, above an estimated 256 MiB of observations, sorted
temporary observation arrays reduce peak RAM. No observations, candidates
or bootstrap draws are dropped for performance. The initial new cache
requires a full hourly pass and a filtered native pass; later runs reuse
the fine cache. Disk-backed work may need many GB of temporary space and
the real archive's runtime and 16 GB peak-memory fit are not yet measured.
The prior 1h/4h grid and native 1h clock can be reproduced by explicitly
setting those two representations and base_frequency="1h", with the other
settings unchanged, rather than editing strategy code.

The hedge beta and intercept come from rolling 30-day paired simple-return OLS,
lagged one bar; beta must be positive. Cumulative residual returns over 3, 8,
16 or 32 representation bars are standardized against the preceding 30 days
of rolling residual sums. Entry thresholds are 1, 1.5, 2 and 2.5 standard
deviations; a negative extreme is long the alt/BTC hedge and a positive
extreme is short the alt/BTC hedge. Only the first entry while flat is tested;
the intended position stays open until the score crosses zero or the asset
leaves the eligible universe. A missing score is not a zero crossing.
Forecast targets are fixed-lagged-beta, unit-gross-notional price returns
from the signal close, with complete endpoints and intervening bars. The
forecast targets diagnose predictive power; they are not trading P&L.
They do not exit early on normalization or charge costs and funding.

### Automatic holding-time horizon calibration

The user approved replacing the previous fixed 4h/12h/1d prediction horizons
with a deterministic, fold-local procedure. Before screening, use only the
first 20% of that fold's discovery history to compute holding durations across
all coarse configurations and eligible pairs, separately by representation
and direction. Measure entry at the next native close and residual-normalization or
universe-removal exit proxies as in execution. Convert the native-bar
durations to actual hours before horizon calibration. Invalid entry prices skip
the entry; invalid exit prices defer the exit. Pairs are independent for
this diagnostic: do not apply capital limits, costs, funding, liquidation,
or any return-based ranking. Never force an exit at the calibration cutoff;
open pairs are right-censored there. Report counts, completed-only arithmetic
means, censoring fractions and Kaplan–Meier duration quantiles. The median
requires at least two completed exits and an identifiable survival median
(no arbitrary fallback when the median cannot be estimated).

For each side and resolution, take the unweighted 25th, 50th and 75th
percentiles of eligible configurations' Kaplan–Meier medians (a, b, c).
Freeze prediction horizons a/4, a/2, a, b, c, 2c, 4c rounded half-up to
whole representation candles (minimum one), deduplicated and sorted.
Test the union of both sides' grids within each resolution, with the
existing joint maxT family and all three contrasts, but permit each side
to seed refinement only from its own horizon grid. Use the same frozen
horizons through refinement/confirmation. Discovery inference uses only
events after the calibration boundary, with prior prices for causal warmup;
all targets must end in their own phase. Observations must have valid
targets at all union horizons within their representation. The effective
block and embargo are the greater of 84 days and twice the longest horizon,
rounded up to days. If insufficient calibration, discovery or confirmation
history remains, the affected track/fold stops rather than shortening the
block or manufacturing a horizon. Adding daily candles can lengthen the
effective block/embargo for the entire joint family and make a fold
untestable; do not silently relax the gate. Re-estimate only on the next expanding
training prefix, never using its evaluation or final holdout.

This is a declared exploratory change made after examining prior development
results, not a proof of predictive power. Censoring-adjusted medians assume
noninformative censoring; completed-only means need not estimate the
uncensored mean. The two sides are still independent trading strategies
and the actual exit policy is unchanged. The shared engine supports this
option only when a synchronized panel strategy provides holding_durations;
existing fixed-horizon configurations continue unchanged.

The common engine jointly tests all representations/parameters/horizons and
three contrasts (directional spread and each leg versus zero). The user
subsequently approved treating the sides as independent strategies: a
bullish seed requires bullish_vs_zero, and a bearish seed requires
bearish_vs_zero. Directional contrast remains diagnostic; the other side is
not a required gate. Because this change follows observed development
results, the side-specific tests are exploratory, not fresh confirmatory
evidence. The 84-day block minimum and 4,999 bootstrap draws remain; adaptive horizons may increase the block as described above.

On each development prefix with a seed for either side, the fine-grid family
is the deduplicated union of BOTH sides' significant coarse neighborhoods.
All three contrasts enter the same maxT correction; each side can form
plateaus only inside its own discovery-planned region with its own contrast
significant. Correlation clustering uses only that side's entry indicator.
No fine-grid candidate can bypass the prior chronological confirmation gate.
The two configs run sequentially through the same public engine; each has
separate fold artifacts, weight fitting, PBO, prior-only policy validation,
and development equity. No new standalone runner exists. The development price cache is shared. In a single CLI invocation, this provider
explicitly opts into sharing identical calibration, discovery and confirmation
inference computations. The matching key includes the source data hash and
schema, provider identity, code, fold prefix, refinement and the complete
protocol except the side's required contrast. Confirmation additionally checks
the exact frozen family and parameters. Each track independently applies its
own gate, plateau selection, clustering and weight policy. No cross-run or
holdout decisions are cached; only bounded, run-local aggregate tables are
retained. A second track with a surviving plateau reconstructs the common
confirmation observation panel for clustering rather than retaining it in RAM.

The user approved dimensionless continuous perpetual-pair execution with
5 bps fees plus 5 bps modeled slippage per leg per transaction, actual
funding history from ~/crypto_raw/um_funding, next completed hourly close
fill proxies, and mandatory liquidation at each walk-forward boundary.
For the expanded candle grid the execution proxy now advances one native
5-minute bar, including for 1h/4h/1d signals; funding and close-only margin
checks also use that clock. This is a declared model change from hourly
fills, not a pure runtime optimization. The costs, exposure, interval-jitter
convention, exit rule, phase separation and final holdout are unchanged.
Execution details, which are assumptions not verified exchange behavior:

- Gross entry exposure is capped by available equity and divided into up
  to 30 equal-size slots; hedge units are fixed from lagged beta at entry.
  Gross exposure can drift while the positions are held.
- Each pair is tracked separately, including its BTC leg; no free offset
  or same-price netting across pairs or representatives is assumed.
- Open positions exit at residual normalization or universe removal, on
  the next available native close; a missed entry is skipped rather than
  fabricated. Positions start flat and are liquidated at the last native
  close strictly before each phase boundary (five minutes before midnight
  with this config), avoiding any need to inspect funding timestamps just
  after the boundary.
- Historical funding uses the actual timestamp, charged to prior held
  quantities at the first native close at or after settlement. Funding schedule gaps on
  relevant legs or unpriceable exits explicitly block the affected fold.
  Stale last marks are only used to value already held positions, never
  to fill trades. No assumed zero funding for absent events.
- Provisional close-only maintenance threshold of 10% of gross exposure,
  chosen as a conservative model parameter (not Binance maintenance margin).
  A modeled liquidation closes all pairs and stops that sleeve for the
  phase. No intrabar liquidation dynamics or actual exchange queue model.
- Each representative is independently capitalized. Allocation is fixed
  at fold start, and weights drift until liquidation at fold end. The
  234-day weight windows use fixed allocations initialized at each window
  start on the modeled sleeve paths; CSCV PBO uses fixed candidates on
  the full training paths. This does not claim independent re-execution of
  every 234-day window's underlying positions. The same 16-block PBO,
  candidate grid, averaging, and paired prior-OOS policy comparison apply.
- No separate buy-and-hold curve is included: the two-legged sleeves have
  a cash baseline at one and equal versus trained allocations. An ambiguous
  passive BTC hedge is not silently substituted for this research target.

Run with the same command:
```bash
python run_engine.py --config configs/btc_residual.py
```
Results now live in results/btc_residual_multires/bullish/engine_v3_* and
results/btc_residual_multires/bearish/engine_v3_*. Earlier adaptive-hourly
results remain in results/btc_residual_adaptive. Each fold records
holding_time_calibration.csv and horizon_plan.json if calibration is available.
Earlier fixed-horizon results are preserved separately. With no confirmed plateau the
corresponding fold is cash. A blocked execution fold does not prevent
other folds or the other direction from being tested, but no complete
equity curve is claimed for a track with a missing fold. Per-fold
evaluation_daily_returns.csv, training_execution and evaluation_execution
ledgers document valid individual execution results. Holdout remains
sealed at 2025-07-03 UTC. Synthetic integration verifies the control flow
and modeled accounting; real archive runs are still required.

### Bounded-memory runs and selection recovery

The default CLI worker budget now uses both physical-core approximation and the
visible Linux/cgroup memory limit (1 worker below 6 GiB, at most 2 below 12 GiB,
at most 4 below 20 GiB). Explicit `--workers N` remains an override. The CLI
uses `~/.cache/financial_research_engine/scratch` for temporary disk mappings;
put `--scratch-dir` on a real disk with ample free space, not RAM-backed tmpfs.
Cached numeric panels are read by column into exact disk-backed arrays. The
pre-existing cache-format revision is preserved because the aggregation,
point-in-time universe, column schema, and cutoff have not changed. Update that
revision whenever any of those construction semantics changes. Row hashing is
chunked, with the same hash as the old numeric-panel path. Workers are released
before inference and before execution; the full common observation family,
horizons, embargo, bootstrap draws, and execution assumptions are unchanged.

For shared side-independent selection providers, the CLI atomically checkpoints
completed holding-time calibration, discovery inference, and confirmation
inference in `~/.cache/financial_research_engine/research_checkpoints` by default.
The key binds the development content hash, schema, code, protocol, prefix and
exact refinement family; Python/NumPy/Pandas versions also enter the key.
Incomplete temporary writes cannot be replayed as completed checkpoints. A new
run reconstructs the normal output reports; selection gates are still applied
independently to each track, and correlation observations may be rebuilt. These shared selection-stage checkpoints do not
reuse execution/funding or final equity; later ledger and fold recovery is separate. Older interrupted runs without
these checkpoints cannot automatically recover finished research calculations.
Use `--no-checkpoints` to disable disk persistence or `--no-shared-computations`
to disable both in-run and cross-run sharing. Neither flag changes the tests.

### Crypto contract availability correction

The development coverage audit identified stale, zero-trade candles after
delisting, and three contracts with traded bars before the archive's first
funding observation. The configured crypto loader now applies a separate
post-cache price-availability view: a complete native bar must also have
positive quote volume. The original source cache, daily prior-volume ranking
(including the top-30 cap), timeframe grid and all statistical gates remain
unchanged. No replacement asset or forward-filled research price is introduced.
For the seven implicated delistings the configuration records the exchange
notice publication, effective settlement and source URL. Entry is disabled
from publication; the ledger attempts to exit on the first valid native
close strictly after publication, independently of the signal resolution.
Prices at and after settlement are excluded. This list is not a complete
historical contract master; genuine unresolved missing data still blocks.

A prospective entry before either leg's first observed funding record is
skipped and counted, never filled retrospectively or assigned a guessed rate.
Later coverage gaps on relevant legs remain explicit blockers. An observed
zero-volume bar cannot fill an order; a held leg may use its prior traded
close as a funding valuation proxy only on such an observed bar, counted
separately. At this revision, truly absent settlement prices and unexitable positions
still blocked; see the following funding valuation amendment. The existing actual-rate, fee, slippage and margin assumptions remain.
An open position at a known settlement deadline is explicitly blocked rather
than assigned a fictional liquidation price.

The corrected price view and lifecycle rules change eligible research
observations and duration calibration. Accordingly, the old selection
checkpoints are retained but are not compatible; new checkpoints will be
created under the corrected data/code identity. No archive re-download or
price-cache rebuild is required. The same normal engine command runs both
directions, respecting the original sealed holdout.

### Funding valuation on a missing trade candle

The crypto execution configuration opts into using the latest **already
observed traded close**, which is also the held position's existing mark,
when an actual recorded funding settlement has no valid trade candle.
This is a valuation proxy, not an observed exchange settlement mark or a
trade fill. Both observed zero-volume candles and genuinely absent candles
can use that proxy. No future price or guessed funding rate is used. Missing
rates, missing prior marks, unexitable positions and delisting deadlines
remain blockers. The ledger reports the number of stale funding marks,
number and symbols of missing-candle funding marks, maximum age of the
stale marks in minutes, and gross absolute proxy-valued payment magnitude.
The last measure is not an estimate of the valuation error. Long gaps may
produce less accurate funding valuation; the model does not purport to
reconstruct actual exchange mark prices. No arbitrary maximum gap is
imposed on this funding-only valuation proxy; actual fills still require
a valid current traded close.

This execution-only revision does not alter observations, duration
calibration, horizons, inference, plateau construction or grouping. The
audited transition in configs/funding_proxy_checkpoint_compat.json records
the exact previous and replacement source hashes for the affected modules.
Only those exact replacement hashes can use the previous selection cache
identity; all remaining source hashes, panel content, protocol, schema and
runtime versions still bind the keys. The full actual current code and
execution setting are recorded in each run manifest. Completed selection
checkpoints are reused, where available; execution and weight training are
always recomputed. No holdout data is accessed.

### Native perpetual replay and fold recovery

The native C++ replay uses the same chronological per-bar holdings, asset order,
fees, slippage, funding, stale marks, delisting, entry and exit, margin and
capital-allocation rules. No signals, statistical parameters, fold boundaries,
cost assumptions or holdout access are changed. The original Python replay
remains the numerical reference. C++ is built locally with g++ (-O3,
no fast-math, no fused multiply-add contraction). Scalar arithmetic may
differ from NumPy/BLAS by floating-point rounding; if a collateral or
maintenance decision is within a conservative numerical guard band, the
sleeve is replayed with the original Python code rather than adjusting the
trade threshold. This fallback may be slower. Runtime progress names it.

For the residual strategy, compute each representation's paired factor
and each lookback's score only once per phase, then independently apply
every selected threshold. Work matrices built by asset use column-major
storage, followed by bounded conversion to bar-major storage where the
native replay consumes them. Entry beta is still the alpha/beta estimate
available at the original entry time; no changing hedge ratios mid-trade.
Independent sleeves can be evaluated in grouped order; outputs and weights
retain the original selection order. The earlier RAM-aware worker limit
remains unchanged; do not blindly increase workers under WSL's memory
limit. There is no new external package requirement beyond g++.

Each representative has an atomic JSON checkpoint including its exact
phase identity, candidate, returns, accounting totals, and integrity digest.
The phase binds data content, funding content, execution settings, code,
time bounds and all representatives; stale, incompatible or damaged
checkpoints are refused. Per-representative progress and separate feature
and replay times appear on the console. Completed legacy runs did not
record the funding content hash; explicitly reusing those results assumes
the historical funding archive has not changed. New completed native
phase results verify the funding content prefix when resumed.

To preserve completed folds of an interrupted continuous-panel run, first
stop the old process (after it prints the next fold if you intend to finish
the current fold), then run e.g.:

```bash
python run_engine.py --config configs/btc_residual.py --track bullish \
  --resume-run results/btc_residual_multires/bullish/engine_v3_20261221T210049_453599Z
```

The original results directory is never altered. This creates a new run,
checks the manifest against the identical data, cutoff, strategy, protocol,
execution settings and exact current/audited predecessor code, verifies
contiguous completed folds, and copies their saved reports and daily
ledgers. The causal equal/trained weight policy is reconstructed from all
earlier OOS returns, not changed in response to observed results. Existing
weight fit records, selected labels and per-sleeve/portfolio reconciliation
are checked. Uncompleted or blocked folds and all subsequent folds are
executed normally; a compatible partial native fold's saved representative
checkpoints are reused, and compatible historical statistical checkpoints
remain available. Weight fitting within an unfinished fold may repeat.
The actual present source and the original source manifest hash are
recorded in the new manifest. No arbitrary code differences are treated as
compatible. Legacy files are trusted local artifacts; the new manifest
records the hashes of transferred files, not proof of their original creation.

The --track flag selects one named configuration only; without it the
normal command still processes both directions. --resume-run currently
supports continuous-panel executions with saved daily sleeve returns; it
cannot import a partial legacy training ledger that was never written.
After resuming bullish, run the independent bearish track normally with
--track bearish. The original statistical checkpoint cache is preserved.

Synthetic verification includes the original regression suite, native
versus reference equity and ledger parity, numerical boundary fallback,
funding and delisting blockers, cached features versus original intents,
checkpoint corruption and interruption recovery, completed-fold recovery,
and refusal of changed funding. Run the synthetic kernel benchmark with:

```bash
PYTHONPATH=. python tests/benchmark_perpetual_replay.py
```

It measures replay only, not features, disk I/O, statistical inference or
weight training. On the development executor, 30,000 observations by
61 instruments took 1.434 s in the reference versus 0.0154 s native
(median of three; first compilation excluded), with maximum absolute
equity discrepancy 1.11e-16. This is not a prediction of real archive speed.

### Cached confirmation and grouping projection

The cached inference path also needs correlation grouping. Previously it
rebuilt the complete confirmation observation bank even when only a few
plateau midpoint columns were used. The residual provider now implements
an explicit observation projection: compute **all** original lookbacks for
the common eligibility mask and all original horizons for target validity,
but materialize only the requested midpoint threshold columns, and only
representations with plateaus. This preserves the exact index, NaNs,
targets, intersection and clustering rule. Other panel providers fall back
to a full observation calculation before projection; persistent/session
providers are unchanged. Stage and asset progress is printed.

When resuming a verified continuous-panel source, a completed selection's
correlation matrix and grouping can be reused even if its execution never
finished. The engine first revalidates the frozen full parameter bank,
horizon plan, discovery and confirmation CSVs, refinement plan, plateaus
and matching summary, then reapplies the same complete-link medoid
grouping to the recorded matrix and checks the memberships and chosen IDs
against the original selection files. The transferred file hashes are
recorded in the new selection summary. Legacy source files are trusted
local artifacts, not externally authenticated. If a grouping artifact
is missing or does not reconcile (including a floating-point CSV tie),
the engine rebuilds the exact observation projection instead.
No inference gate, hypothesis family, signal, holding rule, execution
assumption, cutoff or weighting policy is changed. The new compatibility
record audits the precise code transition and preserves previous
statistical cache keys and prior completed-fold resumption.

Synthetic tests verify projection parity with missing prices and differing
lookback warm-ups, reuse with no provider call, refusal of inconsistent
saved grouping, and completed-fold plus incomplete-selection resumption.

## Asset-specific residual portfolios (opt-in exploratory experiment)

Run the same engine, not a separate research runner:

```bash
python run_engine.py --config configs/btc_residual_assets.py
```

The previous pooled bullish/bearish configurations, costs, data provider,
6 candle representations, parameter geometry, 4-year/6-month expanding
schedule, 4,999 bootstrap draws, 84-day minimum block, and 2025-07-03
exclusive holdout are unchanged. This new experiment is exploratory because
it was proposed after inspecting the pooled development results. No pooled
plateau or allocation is reused.

1. For each outer fold freeze the asset roster to every alt historically
   eligible before the common discovery cutoff (not today's top 30).
   The original all-symbol prior-volume membership flags are carried into
   each two-column BTC/alt study; do not rank a two-asset subset. Each asset
   starts its selection chronology at its first positive paired close, so
   that a new listing's calibration is not forced into pre-listing history.
   Its discovery/confirmation dates and adaptive horizon plan are separate.
   Eligibility in later phases still follows the original daily screen and
   announced delistings. Assets without sufficient calibrated history or
   confirmation blocks remain untestable, not successful.
2. Run the existing independent directional discovery, automatic local
   refinement, chronological confirmation and plateau-midpoint correlation
   grouping *within each asset*. Keep both bullish and bearish tracks:
   the absence of pooled bearish evidence does not imply absence of
   asset-specific bearish evidence. Identical directional inference is
   shared within, never between, the assets. In each phase test the local
   joint maxT family at alpha = 0.05 / frozen roster size (Bonferroni).
   Report the local p and asset_family_adjusted_p=min(1,M*p); this is a
   conservative correction for testing many assets, without assuming
   independence. With 4,999 draws the smallest p is 0.0002; a sufficiently
   large roster can make passing impossible. Log that fact, do not silently
   relax significance or change the bootstrap. This controls the extra
   family within a fold/phase, not the history of exploratory experiments.
3. For each selected asset, simulate each confirmed representative as a
   standalone unit-capital alt/BTC pair under the same fee/slippage, actual
   funding, tradeable-candle, settlement and missing-price rules. The
   existing 234-day weight-training grid, averaged winners, and conditional
   PBO use the daily returns of these standalone ledgers. This first layer
   is a **surrogate weight training objective**; it does not enumerate
   every possible actively resized, netted combination. This matters because
   the cost and returns of a combined target are nonlinear in its weights.
4. Interpret each representative as an actually activated held forecast
   s_i in {-1,0,+1}, from intended entry until intended exit (missed entries
   discarded, missing exits retried at a tradeable paired close). Weighted
   net forecast F=sum(w_i*s_i), with nonnegative weights summing to one.
   Target gross pair exposure = |F| times post-transaction-cost equity of
   that asset portfolio, sign(F) sets the alt direction. Hedge beta is the
   weighted average of entry-lagged betas of the active signals aligned with
   the net direction. Zero F is exactly flat even if virtual rules disagree.
   Trade only when this target changes, not every native bar. Each such
   resize nets actual leg quantity changes inside the asset portfolio;
   charge both legs on actual modeled turnover, fund existing quantities
   before orders, and check maintenance and mandatory boundary liquidation.
   Held quantities drift between target changes. One asset's BTC hedge is
   not netted across another asset's portfolio, conservatively.
5. The second layer trains nonnegative capital allocations on the *actual
   net combined training asset portfolio ledgers* (same weight fit/PBO),
   then freezes both sets of weights before evaluation. Initially each asset
   receives its capital fraction; capital then drifts until mandatory fold
   close. No redistributing capital between assets for free each day.
   Equal baseline = equal signal weights within each selected executable
   asset and equal asset weights across them. Trained candidate = both
   learned layers. The existing paired prior-OOS Sharpe gate chooses between
   complete equal and trained policies; the earliest fold uses equal.
   First-layer weights and second-layer training ledger are in-sample on the
   outer training prefix. The second training layer is not an independent
   validation of the first; PBO is conditional and outer evaluation is
   still development.
6. Assets with no confirmed plateau are not allocated capital. An asset
   whose training execution inputs are missing is explicitly blocked and
   excluded before allocation (not after observing evaluation P&L); if all
   selected assets are blocked, the entire fold is blocked. Missing required
   evaluation data blocks the fold; never remove a losing/unavailable
   portfolio retrospectively. Cost assumptions remain provisional, and
   risk checks are modeled at native closes only.

Results go to `results/btc_residual_assets/engine_v3_.../`. Each fold contains
`asset_family.json`, `asset_selection_progress.json`, and the usual selection
tables under `assets/<symbol>/<contrast>/`. Individual net signal training
ledgers and signal weight reports are in the asset subdirectory; its
training/evaluation combined ledger files include gross P&L, cost, funding,
resizing, exposure and exact capital-normalized daily returns. Fold files
`asset_portfolio_results.csv`, `asset_training_daily_returns.csv`,
`asset_evaluation_equal_daily_returns.csv`,
`asset_evaluation_trained_daily_returns.csv`, and `weight_fit/weights.json`
give per-asset results, the capital weights, and first-layer weights.
The root daily/equity files retain the normal engine interface.

Memory remains bounded by processing one BTC/alt history at a time; the
existing threaded maxT batches remain available. No hypothesis or bootstrap
draw is dropped. A larger cross-asset experiment can still take substantially
longer than a pooled one; full archive runtime is unmeasured. Restart with
the **same command**, not pooled --resume-run/--reuse-selection. Completed
asset tracks (including grouping), exact individual and net combined
ledgers, and weight fits are cached under the managed checkpoint root.
All are bound to exact inputs, code and relevant funding/weights, with
artifact hashes; interrupted inference retains the prior shared-stage
checkpoint support. The outer fold policy and output assembly are rebuilt
from recovered stages, not assumed from old evaluation results. Changing
code/data/config requires compatible cache identities; old pooled
checkpoints are intentionally not used for this new experiment.

The new adapter, entry/exit handling, forecast cancellation, resizing,
fee/funding accounting, causal membership, layered training, prior-only
policy choice and restart behavior are covered by synthetic tests. The
actual Binance archive is not present in the development sandbox.

## Exploratory all-pairs discovery (upstream, non-directional)

```bash
python -m pip install -r requirements-pair-discovery.txt
python run_engine.py --config configs/crypto_pair_discovery.py
```

This is a new pair-universe diagnostic, not a directional strategy or an
alternative backtest pipeline. Its `PAIR_SCREEN` config uses the shared panel
loader, bounded worker runtime, and outer four-year/six-month development fold
schedule. No previous directional strategy, checkpoint identity, weights,
execution rule, or final holdout cutoff is modified. Subsequent pair strategies
must still enter the ordinary mandatory directional pipeline.

Default exploratory settings: native hourly cache (same historical prior-day
liquidity screen and contract-availability rules), synchronized complete 4h
prices, Pearson correlation of one-step log returns >= 0.60, at least 90
market-calendar days of shared observations (crypto is 24/7), fixed six ADF
lags (24h at 4h), alpha 0.05, discovery fraction 2/3, 84-day embargo. All new
settings are in `configs/crypto_pair_discovery.py`, not hard-coded in a strategy.
The archive's sealed cutoff remains 2025-07-03 UTC; only historical training
prefixes are analyzed. The roster includes BTC plus all symbols ever in the
original causal top-30 prior-volume universe by the discovery cutoff; known
public delisting notices at that cutoff exclude the affected instruments.
No current top-30/survivorship list or future evaluation data enters selection.
Every unordered pair in the resulting roster is considered, not only BTC pairs.

1. Compute the discovery correlation matrix and pairwise valid return counts.
   Never bridge missing-price gaps when computing a return. Keep at least 90
   days' worth of paired return observations. The threshold is positive (not
   absolute) for a positive-hedge long/short research hypothesis.
2. For every threshold survivor, perform both orientations of the augmented
   Engle-Granger test on log-price levels with a constant, fixed six ADF lags,
   and no autolag search. Use the longest simultaneous contiguous valid segment
   (most recent on a tie); do not concatenate disconnected price samples. At
   least 90 days of complete shared prices is required. Report each selected
   orientation, hedge beta, segment dates, raw best p, Bonferroni-adjusted pair
   p (two orientations) and Holm p across the full discovery roster's possible
   pairs, treating screened-out/untestable pairs as p=1. The positive beta and
   I(1)-compatibility gates require both level ADF tests not to reject and
   both first-difference ADF tests to reject at the declared alpha. These
   diagnostics are not proof of I(1); asymptotic EG/ADF p-values are not an
   exact finite-sample bootstrap for heteroskedastic crypto prices.
3. Freeze only discovery passes' pairs and regression orientations; test in
   later confirmation with no new correlation-based filter or orientation
   search. Holm-adjust across the frozen family, with the same beta and I(1)
   gates. Report later return correlation, the re-estimated hedge, and a
   diagnostic ADF p-value from the frozen discovery spread plus descriptive
   re-estimated AR(1) half-life. The latter diagnostics do not constitute a
   separate guaranteed hedge-stability test. No execution or P&L is claimed.
4. Report survivors and pair recurrence across the three overlapping outer
   training folds. Repeated selection is a stability diagnostic, not three
   independent experiments. This is exploratory only; the fixed final
   holdout remains untouched and no trades or weights are generated.

Under `results/crypto_pair_discovery/pair_screen_.../`, each fold records
`return_correlation.png`, `return_correlation.csv`, `return_overlap_counts.csv`,
`pair_correlation.csv`, `discovery_cointegration.csv`,
`frozen_confirmation_pairs.csv`, `confirmation_cointegration.csv`, and
`confirmed_pairs.csv`. Root `pair_stability.csv`, `summary.json` and
`manifest.json` summarize selection counts, recurrence and inputs. No archive
re-download should be needed if the existing 1h panel cache matches. Independent
pair tests use the shared RAM-aware process budget; progress is printed every
50 pairs. Restart reruns this relatively small diagnostic (reuses panel cache),
not previously completed directional backtests. Numerical and integration tests
are synthetic; full real-archive duration and results remain unmeasured.

### Rolling pair persistence diagnostic

Run `python run_engine.py --config configs/crypto_rolling_pairs.py` after
installing the pair-discovery requirements. This upstream exploratory diagnostic
is separate from fitting, plateau validation, weighting and executable strategy
research. No selection is automatically converted into a trade. It uses the
same cached 1h development panel, liquidity rules, and exclusive 2025-07-03 UTC
holdout as the preceding pair discovery. Nothing in the directional pipeline
changes.

The config declares synchronized 4h closes, 90/180-day past windows, a 30-day
decision step, 30/90-day forward windows, a 0.60 positive return-correlation
threshold, 85% minimum contiguous shared history per window, six fixed ADF
lags and alpha 0.05. Crypto days are 24-hour market days. At each decision date
use the causal top-30 prior-volume roster plus BTC, **not** the union of
historical members used in the static screen. Known delisting announcements
exclude instruments at decision time. Past windows end on that date; future
windows start with the following completed candle. Use only a boundary-attached
contiguous suffix/prefix of valid shared prices; no forward fill, gap bridging,
or later convenient segment. The minimum bar count rounds up to whole days.
Past correlation uses all valid adjacent paired returns within the past window.

For each eligible pair and lookback, test Engle-Granger log prices in both
orientations (Bonferroni within pair), with positive beta and level/difference
ADF compatibility as in the static study. Report nominal passes (orientation
adjusted but not adjusted across pairs) and strict Holm passes across the full
pair x lookback family at each date, assigning skipped hypotheses p=1.
Nominal passes are descriptive classifications only, not confirmed discoveries.

Compare future stationarity of past passes and comparable fails (eligible,
positive beta, tested, I(1)-compatible). Re-estimate EG with the orientation
fixed; separately apply ADF to the future spread using the frozen past hedge
ratio and intercept, without re-estimation. Keep future missing/non-testable
outcomes explicit. Both forward tests report nominal rates and per-date,
per-horizon Holm results for their respective full pair x lookback families.
A frozen-spread ADF with an intercept can pass even if the equilibrium level
moves, so report mean shifts in past standard deviations, spread-volatility
ratios, relative hedge-ratio changes and estimated past half-life as well.
None of these are execution tests or proofs of stable equilibrium.

Historical dates before the first outer fold and the three existing outer
development evaluation folds are reported separately. Forward samples do not
cross these boundaries or the holdout; each horizon's forward samples are
disjoint (90-day horizon every third decision date). Past windows overlap.
Report the fraction of tested snapshots passing and consecutive passing
snapshot episodes, with censoring at missing observations, roster/screen
removals and phase boundaries. Episode span is the elapsed time between first
and last passing observations, **not** the actual lifetime of a regime.

Compare pass/fail forward rates also within the same date and return-correlation
bin, averaging bin differences weighted by the smaller group's sample size
and giving each matched date equal weight. These are exploratory conditional
rates, not a significance test of predictability: shared assets, overlapping
past windows, small numbers of independent dates, and repeated families across
dates prevent interpreting pair counts as independent trials. No claims of
profitability, trading signal validity or confirmed portfolio selection follow.

Output under `results/crypto_rolling_pairs/rolling_pair_.../`:
`summary.json`, `rolling_states.csv`, `forward_results.csv`, `episodes.csv`,
`pair_persistence.csv`, `persistence_summary.csv`, `persistence.png`, and
`manifest.json`. Progress is printed per decision date and every 100 pair
jobs. Jobs use the existing bounded RAM-aware process pool. Each completed
snapshot is stored atomically with checksums and a run manifest binding the
development data, protocol, numerical library versions and source code.
To resume after interruption, repeat the same command with
`--resume-run results/crypto_rolling_pairs/rolling_pair_<actual_run_name>`.
Verified completed snapshots are reused; the unfinished one is recomputed.
Synthetic numerical, causality, parallel parity and resume tests are included;
real-archive runtime and outcomes have not been measured here.
