"""Data-free controls for demonstrating the public research pipeline.

The artificial sequence deliberately has return persistence. The purpose is to
exercise discovery, refinement, confirmation, grouping and execution—not to
model the market or demonstrate investment performance. The second control
has no informative forecast and must stay in cash.
"""
import numpy as np
import pandas as pd

from research.general import (
    ExecutionSpec,
    ParameterSweep,
    ResearchClock,
    ResearchProtocol,
    StrategySpec,
)


def make_prices():
    rng = np.random.default_rng(42)
    observations = 420
    direction = np.where((np.arange(observations) // 8) % 2, -1.0, 1.0)
    returns = direction * rng.uniform(0.005, 0.02, observations)
    return pd.DataFrame({
        "timestamp": pd.bdate_range("2010-01-01", periods=observations, tz="UTC"),
        "close": 100 * np.exp(np.cumsum(returns)),
    })


def coordinate_to_value(value):
    return value


def persistence_forecast(close, strength):
    """Only the completed close and its predecessor enter the forecast."""
    return np.sign(close.diff()) * (0.7 + 0.05 * strength)


def constant_forecast(close, strength):
    """A constant forecast cannot distinguish future return distributions."""
    return pd.Series(1.0, index=close.index)


def make_config(name, forecast):
    prices = make_prices()
    strategy = StrategySpec(
        name=f"synthetic_{name}",
        forecast=forecast,
        sweeps=(
            ParameterSweep(
                "strength",
                (1.0, 2.0, 3.0),
                (1.0, 2.0, 3.0),
                coordinate_to_value=coordinate_to_value,
            ),
        ),
        frequencies=("1d",),
    )
    # Deliberately small test-only settings; no real-market protocol is changed.
    protocol = ResearchProtocol(
        horizons=("1d", "2d"),
        clock=ResearchClock(1, {"1d": 1}, 252),
        initial_days=320,
        evaluation_days=40,
        block_days=4,
        n_boot=199,
        cusum_span=5,
        cusum_threshold=0.05,
        adaptive_days=10,
    )
    return {
        "data": prices,
        "strategy": strategy,
        "protocol": protocol,
        "cutoff": prices.timestamp.iloc[-1] + pd.Timedelta(days=1),
        "instrument_kind": "spot",
        "execution": ExecutionSpec(cost_per_side=0.001),
        "output_dir": f"results/demo_synthetic/{name}",
    }


CONFIGS = {
    "positive_control": make_config("positive_control", persistence_forecast),
    "negative_control": make_config("negative_control", constant_forecast),
}
