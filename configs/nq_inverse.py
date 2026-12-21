"""Inverse Donchian: exploratory on development data; no implicit futures fill model."""
from research.general import ResearchClock, ResearchProtocol
from strategies.donchian_market import inverse_strategy

ROWS_PER_DAY=1380
BAR_ROWS={"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}

CONFIG=dict(
    data="~/nasdaq_continuous/NQ/NQ_1m.csv",
    cutoff="2023-07-28T06:50:24Z",
    instrument_kind="futures",
    strategy=inverse_strategy(ROWS_PER_DAY,BAR_ROWS),
    protocol=ResearchProtocol(horizons=("1d","7d","30d","90d"),
        clock=ResearchClock(ROWS_PER_DAY,BAR_ROWS,days_per_year=252),
        initial_days=4*252,evaluation_days=126,alternative="two-sided"),
    execution=None, # intentionally blocked until an actual futures model is declared
)
