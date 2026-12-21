"""Only the strategy and execution specifications are user-modifiable."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import math
import pandas as pd


@dataclass(frozen=True)
class ParameterSweep:
    """An ordered one-dimensional path through a strategy's parameter space.

    Parameters may be numbers, strings, tuples, dictionaries, etc. Coordinates
    are numeric distances used to select the midpoint, not performance scores.
    For several parameter families supply several sweeps. Never infer distances
    between arbitrary categorical or unordered multidimensional parameters.
    """
    name: str
    values: tuple[Any, ...]
    coordinates: tuple[float, ...]
    labels: tuple[str, ...] | None = None
    return_horizon_days: int | None = None
    reference_values: tuple[Any, ...] | None = None
    # Explicit interpolation contract for the current engine; no inference
    # from string/tuple labels. Legacy coarse-only runners may omit these.
    coordinate_to_value: Callable[[float], Any] | None = None
    coordinate_to_reference: Callable[[float], Any] | None = None
    refinement_scale: str = "linear"
    refinement_integer: bool = False

    def __post_init__(self):
        if not self.name or not self.values or len(self.coordinates)!=len(self.values):
            raise ValueError("A sweep needs a name, values, and one coordinate per value.")
        if any(not math.isfinite(float(x)) for x in self.coordinates):
            raise ValueError("Parameter coordinates must be finite.")
        if any(b<=a for a,b in zip(self.coordinates,self.coordinates[1:])):
            raise ValueError("Parameter coordinates must be strictly increasing.")
        labels=tuple(map(str,self.values)) if self.labels is None else tuple(self.labels)
        if len(labels)!=len(self.values) or len(set(labels))!=len(labels):
            raise ValueError("Parameter labels must be unique within a sweep.")
        object.__setattr__(self,"labels",labels)
        if self.return_horizon_days is not None and (not isinstance(self.return_horizon_days, (int,float)) or not math.isfinite(self.return_horizon_days) or self.return_horizon_days<=0):
            raise ValueError("Matched horizon must be positive; the run protocol validates membership.")
        if self.reference_values is not None and len(self.reference_values)!=len(self.values):
            raise ValueError("Provide one reference parameter per candidate.")


@dataclass(frozen=True)
class StrategySpec:
    """Causal forecast on completed sampled closes; scale [-1,+1], NaN warm-up.

    A parameter is passed unchanged to forecast. The engine does not inspect
    the trading formula. Increment version if external dependencies change.
    """
    name: str
    forecast: Callable[[pd.Series, Any], pd.Series]
    sweeps: tuple[ParameterSweep, ...]
    version: str="1"
    # Optional clock-aware batch forecast, evaluated at the actual query times.
    forecast_at: Callable | None = None
    # Optional original forecast required to pass at the same horizon.
    reference_forecast: Callable | None = None
    # The strategy declares its nominal sampling frequencies.
    frequencies: tuple[str, ...] | None = None
    # Optional strategy-specific constraint on representation and parameter.
    parameter_allowed: Callable[[str, Any], bool] | None = None

    def __post_init__(self):
        if not self.name or not callable(self.forecast) or not self.sweeps:
            raise ValueError("Provide a strategy name, forecast callable and parameter sweeps.")
        if len({s.name for s in self.sweeps})!=len(self.sweeps):
            raise ValueError("Sweep names must be distinct.")
        if self.forecast_at is not None and not callable(self.forecast_at):
            raise ValueError("forecast_at must be callable.")
        if self.reference_forecast is not None:
            if not callable(self.reference_forecast) or any(
                s.reference_values is None or s.return_horizon_days is None for s in self.sweeps):
                raise ValueError("Reference gate requires a callable, corresponding parameters, and a matched horizon.")
        elif any(s.reference_values is not None for s in self.sweeps):
            raise ValueError("Reference parameters require a reference forecast.")
        if isinstance(self.frequencies, str) or not self.frequencies:
            raise ValueError("Provide a nonempty sequence of sampling frequencies.")
        frequencies = tuple(self.frequencies)
        steps = [pd.Timedelta(f) for f in frequencies]
        if any(pd.isna(t) or t <= pd.Timedelta(0) for t in steps):
            raise ValueError("Sampling frequencies must be positive fixed durations.")
        if len(set(steps)) != len(steps):
            raise ValueError("Sampling frequencies must be distinct.")
        object.__setattr__(self, "frequencies", frequencies)
        if self.parameter_allowed is not None and not callable(self.parameter_allowed):
            raise ValueError("parameter_allowed must be callable.")
        if not self.version:
            raise ValueError("Provide a strategy version.")


@dataclass(frozen=True)
class ExecutionSpec:
    """Position mapping and costs are independent of forecast selection.

    cost_per_side: commission + half-spread/slippage as a fraction of notional.
    long_cash: equal-weight mean of positive signal values (0..1).
    long_short: equal-weight mean of signed values (-1..1).
    Short-specific costs and margin must be supplied explicitly; this is a
    simplified fully collateralised short model, not an exchange emulator.
    """
    position: str="long_cash"
    cost_per_side: float=0.00105
    position_threshold: float=0.05
    short_borrow_apr: float|None=None
    maintenance_margin: float|None=None
    exposure_multiplier: float=1.0
    long_borrow_apr: float|None=None

    def __post_init__(self):
        if self.position not in ("long_cash","long_short"):
            raise ValueError("Position must be long_cash or long_short.")
        if not math.isfinite(self.cost_per_side) or not 0<=self.cost_per_side<1:
            raise ValueError("Cost must be a nonnegative fraction below 1.")
        if not math.isfinite(self.position_threshold) or not 0<self.position_threshold<=1:
            raise ValueError("Position threshold must be in (0,1].")
        if not math.isfinite(self.exposure_multiplier) or self.exposure_multiplier<=0:
            raise ValueError("Exposure multiplier must be finite and positive.")
        if self.cost_per_side*self.exposure_multiplier>=1:
            raise ValueError("Exposure multiplier is incompatible with transaction costs.")
        needs_short=self.position=="long_short"
        needs_long=self.exposure_multiplier>1
        if needs_short:
            if (self.short_borrow_apr is None or not math.isfinite(self.short_borrow_apr)
                or self.short_borrow_apr<0):
                raise ValueError("Long/short requires an explicit short_borrow_apr.")
        elif self.short_borrow_apr is not None:
            raise ValueError("Short borrowing cost requires long/short execution.")
        if needs_long:
            if (self.long_borrow_apr is None or not math.isfinite(self.long_borrow_apr)
                or self.long_borrow_apr<0):
                raise ValueError("Leveraged targets require an explicit long_borrow_apr.")
        elif self.long_borrow_apr is not None:
            raise ValueError("Long borrowing cost requires an exposure multiplier above 1.")
        if needs_short or needs_long:
            if (self.maintenance_margin is None or not math.isfinite(self.maintenance_margin)
                or not 0<self.maintenance_margin<1):
                raise ValueError("Borrowing requires an explicit maintenance_margin.")
            if self.exposure_multiplier*self.maintenance_margin>=1:
                raise ValueError("Maximum target would violate the assumed maintenance margin.")
        elif self.maintenance_margin is not None:
            raise ValueError("Maintenance margin is not applicable without borrowing.")
