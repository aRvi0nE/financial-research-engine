# Financial Research Engine — methodology v1.0

A single training-data-only predictive-power pipeline. No classifier, trade
simulation, or position sizing. The original project archive is unchanged.

## Run

Extract the ZIP into a new directory. Use your existing WSL Python virtual
environment, or create one if needed. From the extracted directory:

```bash
python -m pip install -r requirements.txt
python main.py
```

Edit **only these three inputs** in main.py:

```python
DATA = "BTCUSDT_1m.csv"
STRATEGY = donchian_signal
PARAMETERS = LOOKBACKS
```

DATA must be the full, unsplit minute dataset. It can be a CSV or ZIP with
one CSV inside. An absolute path is also fine. LOOKBACKS is the exact
76-lookback bank from the previous main.py, including the original grid and
both investigated plateau regions. You can instead supply a predefined
parameter list, e.g. ["3d", "42d", "225d"]. Every item in the list is tested
on every available selected sampling representation.

The full original bank is the default: with five representations and four
return horizons this is 1,520 comparisons. A smaller bank is not a new,
independent confirmation if you chose it because of previous results.

## Input format

One row per completed minute candle, in UTC:

| Column | Meaning |
| --- | --- |
| timestamp | Completed candle timestamp (not opening time) |
| close | Closing price |
| volume | Actual traded base quantity (optional) |
| quote_volume | Actual traded quote value (optional) |
| trade_count | Actual number of trades (optional) |

The BTC downloader's original format works without editing: open_time_us
is interpreted as the candle's opening time in microseconds, and one minute
is added exactly as in the previous main.py. quote_asset_volume and
number_of_trades are recognized aliases. Extra columns are retained in the
saved splits but are not used in the test. Generic numeric timestamps
require an explicit timestamp_unit (s, ms, us or ns) via the API. Do not
substitute quote sizes for executed trading volume. Unavailable activity
columns are excluded from the sampling comparison rather than fabricated.

No interpolation, duplicate rows, or backward fill. Prices must be positive
and the training history must be sufficiently long for the full lookback
bank, volatility warm-up and bootstrap. Missing exact future timestamps
(including closed-market sessions) cause those events to be excluded from
the common test sample. This matters when comparing with BTC.

## Frozen methodology

1. **Split:** The first 80% of elapsed calendar time is training; the
   remainder is reserved for later testing. No holdout prices enter research.
2. **Sampling:** On training only, use the existing five reference
   frequencies (1min, 5min, 15min, 1h, 4h). The first 20% of complete
   training calendar time (at least 30 days) is calibration history.
   Activity thresholds use the previous 30 completed UTC days.
   Rank available sampling methods at each frequency on the same
   four diagnostics: weekly bar-count variation, mean absolute return
   autocorrelation (lags 1–10), monthly return-variance variation,
   Jarque–Bera divided by observation count. Preserve the existing
   Pareto ranking and fixed tie preference dollar, volume, tick, time.
   Keep the winner at each available frequency; no ranking across
   frequencies and no selection based on strategy performance.
3. **Common events:** Symmetric CUSUM on raw log returns, normalized by
   prior known daily volatility (EWM span 100; threshold 1 volatility
   unit). Return events only during the sampling evaluation interval.
4. **Signals:** For each selected representation and every parameter,
   obtain the signal at the last completed sampled bar at or before
   each CUSUM event. Only keep events with all configurations available.
   Donchian uses previous closes over the elapsed calendar-time
   lookback, excluding the current close; state persists until the
   reverse breakout. Preserve the original strategy warm-up.
5. **Predictive power:** At those events, measure simple price returns
   over 1, 7, 30 and 90 calendar days. Require exact prices at all four
   horizons and the same observations for the entire parameter family.
   Compare mean future return after +1 with mean future return after -1.
   The reported difference is in percentage points.
6. **Statistical test:** Same one-sided centered circular block bootstrap
   as the original predictive_power.py. Aggregate centered contributions
   by calendar day, including zero-event days; draw 180-day blocks with
   replacement, wrapping around the end of the calendar series.
   Perform 4,999 draws (seed 42), using the same block locations for all
   tests. Scale each observed difference and its simulated counterparts
   by its bootstrap standard error. Compare each observed standardized
   result against the maximum standardized result across the entire
   search in each draw. Adjusted p-values use the add-one correction.
   The family p-value tests whether ANY tested configuration has positive
   predictive power. A positive family result below 0.05 passes the
   **training screen**, not final strategy validation.

The results still use the same test and calculation, not a new strategy
selection rule. A close-only predictive test does not estimate trading
profitability after fees. Dependence is approximated by the 180-day blocks;
this is a frozen research choice, not a guarantee of valid inference for
every possible asset. The adjustment covers the supplied configurations
and horizons, not other research runs or assets you previously explored.

No triple-barrier outcomes, weighting, sequential bootstrap, purged
cross-validation, classifier, SFI or MDA. The old 24-hour label eligibility
filter is redundant for events with a complete 90-day future return.

## Results

Each run creates a fresh timestamped folder under results/:

- summary.json — fixed methodology/settings, exact cutoff, counts,
  available sampling winners, family p-value and training PASS/FAIL.
- sampling_ranking.csv — the existing sampling diagnostic table.
- predictive_power_results.csv — same columns as before, including adjusted p.
  The historical column name "lookback" holds the parameter label.
- predictive_power.png — complete parameter bank, one panel per future horizon.
- plateau_2_11d.png and plateau_150_365d.png — original detail regions
  if included for Donchian. Dots mark adjusted p < 0.05.
- features.csv and events.csv — exact common events used for the test,
  with the aligned signals and the CUSUM information.
- train.csv and test.csv — reserved chronological split, using canonical
  timestamp and recognized activity column names.

A completed run has summary.json. Invalid or insufficient data stops with an
error (not a fabricated PASS or FAIL). A parameter never producing both
bullish and bearish states makes the full bank untestable on that sample.
The test requires at least 360 calendar days of eligible events.

## Using another strategy

Add a function in a new file inside strategies/. It receives a series of
sampled completed closing prices, with a chronological UTC DatetimeIndex,
and one member of PARAMETERS. Return a pandas Series with exactly the same
index. Use +1 for bullish, -1 for bearish, NaN only for unavailable signals.
The current test is explicitly for binary directional signals. It does not
accept continuous position sizes yet. The strategy must not access future
prices; the engine cannot prove arbitrary user code is causal.

Import that function in main.py, assign STRATEGY to it, and specify its
parameters. Include all configurations you intend to test in one run.

You may also call the engine directly:

```python
from research.engine import run_research
from strategies.donchian import donchian_signal, LOOKBACKS

folder = run_research("BTCUSDT_1m.csv", donchian_signal, LOOKBACKS)
```

Optional API arguments:
- cutoff: exact existing split boundary in UTC, to keep it fixed even if the
  source is later extended.
- timestamp_unit: numeric timestamp units, only if using a numeric timestamp
  column.
- output_dir: base results directory (default "results").
- save_splits=False: avoid writing the two potentially large split CSVs.
  Separation still happens.

Neither Carver weight training nor out-of-sample predictive testing is
implemented here. They are the next separate stages, not a part of this
frozen training screen.
