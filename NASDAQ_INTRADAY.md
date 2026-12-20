# NQ intraday trend predictive study

Add these files to the existing project. No existing engine or strategy is
replaced. The same 375 settings and 4 future-return windows from the BTC
strategy are inherited, along with the same bootstrap and plateau selection.
The NQ source is the forward-ratio-adjusted continuous research CSV.

Run from the existing project virtual environment:

    python -m pip install pandas_market_calendars
    python run_nasdaq_intraday.py

Default exclusive cutoff: 2023-07-28 06:50:24 UTC, based on the 80% elapsed-time
split of the recorded NQ dataset (2009-12-31 00:12 UTC to 2026-12-18 14:30 UTC).
The original loader discards rows at/after the cutoff before indicators,
outcomes or tests are computed. No holdout research is performed here.

The adaptation is a strategy-level US regular cash-session calendar, not a
change to futures trading hours. Trend indicators continue to use available
overnight futures prices. The noise band uses prior *normal* 09:30–16:00 NY
sessions, excluding holidays and early-closing sessions. An early-close day's
actual scheduled closing time is still used for the next day's gap anchor.
Missing observations are not filled. No future completeness of the current
session is required to observe an entry. Current session signals are evaluated
only from information available up through the observation. The existing
exact-endpoint forward-return test is unchanged.

pandas_market_calendars NYSE is used as a standard US cash-equity calendar
proxy. It is not a full CME futures calendar. Calendar version and actual
used schedule are recorded. The fixed entry times and normal-session rule
were chosen before computing NQ predictive results. The historical calendar
is not independently audited against exchange notices for all dates.

The existing test measures bullish-minus-bearish mean returns, with each
side's mean and observation count additionally reported. Its significance is
joint directional association, not separate significance of each side.

This is a predictive study, not a backtest. The execution layer will later
need raw contract prices, proper futures quantities, costs and calendar,
and missing-data handling. It must not simulate futures P&L directly from
the back-adjusted or forward-adjusted prices.
