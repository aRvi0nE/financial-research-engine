# Quote-supported futures candle coverage

## Install and run

Requires the previously installed Nasdaq intraday study, parameter refinement
update, and the same virtual environment used to decode NinjaTrader parquet
files. Extract this archive into the existing repository. The original
strategy adapter is replaced only to allow an optional data-level candle
builder; its default strict behavior is preserved. No statistical engine
module is replaced.

From the project directory:

    python run_nasdaq_quote_supported.py

This runs the **coverage audit only**. Default paths are
`~/nasdaq_raw` and `~/nasdaq_continuous/NQ/NQ_1m.csv`.
The original exclusive NQ holdout cutoff is retained. The neighboring
`rolls.csv` and `summary.json` are required; do not reconstruct rolls.

The audit prints counts of recorded trade minutes and positive two-sided
quote-only minutes by year, plus strict versus corrected eligible
observations for the 15-minute candle / two-hour target.
Full tables for all original candle sizes and horizons are saved under
`results/nq_quote_coverage_.../`:
- `quote_coverage_by_year.csv` (UTC year; coverage counts, not a calendar
  classification of scheduled trading minutes);
- `eligible_by_year.csv` (New York year; complete forward targets only);
- `summary.json` (policy, inputs and frozen boundary).

After reviewing coverage, the unchanged statistical procedure can be run on
the new data policy using:

    python run_nasdaq_quote_supported.py --run-study

The original runner is still available for exact comparison.
The corrected study has a distinct result directory name.
The original 1,500 discovery comparisons, chronological split, embargo,
refinement rules, bootstrap settings and significance threshold are unchanged.
No parameter is selected from the holdout.

## Why this correction?

Earlier 15-minute candles were rejected if even one of their 15 source
minutes lacked a Last (trade) bar. The longest continuous price-history
requirement was 41 of these candles. This discarded most early NQ
observations, despite approximately 95% of individual eligible-time
15-minute candles being complete in 2010–14.

A missing Last minute may reflect no recorded trades, rather than a failure
of the whole data feed. We already have separately downloaded Bid and Ask
minute observations. This update uses them as supporting evidence of market
data activity.

## Fixed policy

For a minute to count toward coverage, it must have either:
- an original Last observation; or
- a matching same-minute positive, non-crossed Bid/Ask pair.

Use only the active contract as defined by the previous continuous-series
roll ledger. The old contract owns the anchor minute and the new contract
owns later minutes. Quotes from another contract cannot fill a gap.

A time candle is eligible only when **every** constituent minute has this
coverage evidence and the interval contains **at least one** observed Last
bar. The candle's OHLC is the first recorded trade-bar open, maximum real
high, minimum real low and last recorded trade-bar close. No quote price,
forward-filled minute, or artificial trade volume is introduced. An interval
with no actual trade bars remains unavailable even if every minute has quotes.
If there is no Last observation at the very end of a valid candle, its close
is the last actual trade price inside that candle, known by the candle end.
The adapter nevertheless requires a recorded Last at an actual forecast
timestamp; exact observed forward-price endpoints and session anchors remain
unchanged. Prior-session noise lookbacks may use valid aggregate closes.

The quote evidence is clipped to each supplied training prefix. No future
quote, holdout result, or future trade is used to establish a candle's
eligibility. Gaps without either trade or valid quote evidence remain invalid;
there is no interpolation across closed sessions or outages.

This is a **quote-supported coverage proxy**, not proof of trade-feed
completeness. Bid and Ask minute closes are not synchronized executable
spreads; it is possible for the trade feed to have missing records while the
quote feed remained active. Do not treat this policy as an execution-price
model. Retaining a partially observed trade candle can understate its
true high/low if trades were missed. The raw series, files, roll decisions,
and costs are unchanged. Keep both data versions and record that the new
policy was introduced after observing the original development imbalance.
The holdout remains reserved. If coverage is still poor, do not keep
loosening the rule in response to predictive results.

## Tests

    python -m unittest discover -s tests -p test_futures_candles.py

Five new tests cover incomplete candles, unsupported gaps, quote-only
intervals, observed target endpoints, prefix causality, equivalence in the
absence of quotes, coverage counts, roll ownership and invalid quotes, and
the original NQ observation provider on a synthetic regular-session calendar.
The six existing refinement regression tests were also rerun successfully.
The local actual NQ parquet data and installed pyarrow/calendar packages
were unavailable in the test environment; the raw-reader integration and
real-data coverage improvement must be checked by running the local audit.
