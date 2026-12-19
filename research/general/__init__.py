"""Strategy-independent directional-forecast research engine."""
from .spec import StrategySpec, ParameterSweep, ExecutionSpec
from .weighting import run_engine

__all__ = ["StrategySpec", "ParameterSweep", "ExecutionSpec", "run_engine"]
