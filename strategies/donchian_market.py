"""Original 76-point Donchian grid on observation-count market time."""
from dataclasses import replace
import pandas as pd
from strategies.definitions import donchian_spec, ORIGINAL_FREQUENCIES


def strategy(observations_per_day,observations_per_bar):
    base=donchian_spec()
    def allowed(frequency,lookback):
        # A virtual day is exactly observations_per_day source rows.
        # Preserve the minimum three nominal candle counts rule.
        return (pd.Timedelta(lookback).value*int(observations_per_day)
                >= 3*int(observations_per_bar[frequency])*pd.Timedelta(days=1).value)
    return replace(base,name="donchian_nq_market_time",version="frozen-76-market-count-min3",
                   frequencies=ORIGINAL_FREQUENCIES,parameter_allowed=allowed)


def inverse_strategy(observations_per_day, observations_per_bar):
    """Exploratory inverse: minus the ORIGINAL persistent breakout state."""
    base = strategy(observations_per_day, observations_per_bar)
    def inverse(close, lookback):
        return -base.forecast(close, lookback)
    return replace(base, name="inverse_donchian_nq_market_time",
                   version=base.version+"-inverse", forecast=inverse)
